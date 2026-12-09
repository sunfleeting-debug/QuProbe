# === Segment 0 ===
import io
import os
import struct
import sys
import tempfile
import warnings
import pytest
import wave

def _make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def _make_writer():
    """Create a Wave_write with valid params so close() won't raise."""
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    return w

def test_chunk_eof_on_short_name_s0_1():
    f = io.BytesIO(b'RI')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_eof_on_short_size_s0_2():
    f = io.BytesIO(b'RIFF\x00\x00')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_inclheader_subtracts_eight_s0_3():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 20) + b'x' * 12)
    c = wave._Chunk(f, bigendian=False, inclheader=True)
    assert c.chunksize == 12

def test_chunk_seek_whence_1_and_2_s0_4():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 8) + b'abcdefgh')
    c = wave._Chunk(f, bigendian=False)
    c.read(2)
    c.seek(1, 1)
    assert c.tell() == 3
    c.seek(-1, 2)
    assert c.tell() == 7

def test_chunk_seek_out_of_range_s0_5():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(RuntimeError):
        c.seek(5, 0)
    with pytest.raises(RuntimeError):
        c.seek(-1, 0)

def test_chunk_seek_after_close_s0_6():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0, 0)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.read(1)
    with pytest.raises(ValueError):
        c.skip()

def test_chunk_read_align_odd_size_s0_7():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 3) + b'abc' + b'\x00' + b'ZZ')
    c = wave._Chunk(f, bigendian=False)
    data = c.read()
    assert data == b'abc'
    assert c.size_read == 4
    assert f.read(2) == b'ZZ'

def test_chunk_read_no_align_odd_size_s0_8():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 3) + b'abc' + b'\x00' + b'ZZ')
    c = wave._Chunk(f, bigendian=False, align=False)
    data = c.read()
    assert data == b'abc'
    assert c.size_read == 3
    assert f.read(3) == b'\x00ZZ'

def test_chunk_read_returns_empty_when_exhausted_s0_9():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 2) + b'ab')
    c = wave._Chunk(f, bigendian=False)
    assert c.read() == b'ab'
    assert c.read() == b''

def test_chunk_skip_non_seekable_s0_10():

    class NonSeekable:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def tell(self):
            raise OSError('no tell')
    data = b'RIFF' + struct.pack('<L', 5) + b'hello'
    f = NonSeekable(data)
    c = wave._Chunk(f, bigendian=False)
    c.skip()
    assert c.size_read == 5

def test_chunk_skip_eof_non_seekable_s0_11():

    class NonSeekable:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def tell(self):
            raise OSError('no tell')
    data = b'RIFF' + struct.pack('<L', 10) + b'abc'
    f = NonSeekable(data)
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(EOFError):
        c.skip()

def test_read_not_riff_s0_12():
    data = b'XXXX' + struct.pack('<L', 4) + b'WAVE'
    with pytest.raises(wave.Error, match='RIFF'):
        wave.Wave_read(io.BytesIO(data))

def test_read_not_wave_s0_13():
    data = b'RIFF' + struct.pack('<L', 4) + b'XXXX'
    with pytest.raises(wave.Error, match='WAVE'):
        wave.Wave_read(io.BytesIO(data))

def test_read_data_before_fmt_s0_14():
    data = _make_wave_bytes(include_fmt=False)
    with pytest.raises(wave.Error, match='data chunk before fmt'):
        wave.Wave_read(io.BytesIO(data))

def test_read_missing_data_chunk_s0_15():
    data = _make_wave_bytes(include_data=False)
    with pytest.raises(wave.Error, match='missing'):
        wave.Wave_read(io.BytesIO(data))

def test_read_unknown_format_tag_s0_16():
    data = _make_wave_bytes(fmt_tag=4660)
    with pytest.raises(wave.Error, match='unknown format'):
        wave.Wave_read(io.BytesIO(data))

def test_read_bad_sample_width_s0_17():
    data = _make_wave_bytes(sampwidth=0)
    with pytest.raises(wave.Error, match='bad sample width'):
        wave.Wave_read(io.BytesIO(data))

def test_read_bad_nchannels_s0_18():
    data = _make_wave_bytes(nchannels=0)
    with pytest.raises(wave.Error, match='bad # of channels'):
        wave.Wave_read(io.BytesIO(data))

def test_read_truncated_fmt_chunk_s0_19():
    body = b'WAVE' + b'fmt ' + struct.pack('<L', 16) + b'\x01\x00\x00\x00'
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        wave.Wave_read(io.BytesIO(data))

def test_read_extensible_unknown_subformat_s0_20():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 16
    data = _make_wave_bytes(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    with pytest.raises(wave.Error, match='unknown extended format'):
        wave.Wave_read(io.BytesIO(data))

def test_read_extensible_pcm_subformat_ok_s0_21():
    extra = struct.pack('<HHL', 22, 16, 0) + wave.KSDATAFORMAT_SUBTYPE_PCM
    data = _make_wave_bytes(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    with wave.Wave_read(io.BytesIO(data)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2

def test_read_extensible_truncated_subformat_s0_22():
    extra = struct.pack('<HHL', 22, 16, 0)
    data = _make_wave_bytes(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    with pytest.raises(EOFError):
        wave.Wave_read(io.BytesIO(data))

def test_read_setpos_out_of_range_s0_23():
    data = _make_wave_bytes(nframes=4)
    with wave.Wave_read(io.BytesIO(data)) as w:
        with pytest.raises(wave.Error, match='position not in range'):
            w.setpos(-1)
        with pytest.raises(wave.Error, match='position not in range'):
            w.setpos(w.getnframes() + 1)

def test_read_readframes_zero_s0_24():
    data = _make_wave_bytes(nframes=4)
    with wave.Wave_read(io.BytesIO(data)) as w:
        assert w.readframes(0) == b''

def test_read_rewind_and_tell_s0_25():
    data = _make_wave_bytes(nframes=4, sampwidth=1)
    with wave.Wave_read(io.BytesIO(data)) as w:
        w.readframes(2)
        assert w.tell() == 2
        w.rewind()
        assert w.tell() == 0

def test_read_getparams_namedtuple_s0_26():
    data = _make_wave_bytes(nchannels=2, sampwidth=2, framerate=44100, nframes=8)
    with wave.Wave_read(io.BytesIO(data)) as w:
        p = w.getparams()
        assert p.nchannels == 2
        assert p.sampwidth == 2
        assert p.framerate == 44100
        assert p.nframes == 8
        assert p.comptype == 'NONE'
        assert p.compname == 'not compressed'

def test_read_getmarkers_deprecated_s0_27():
    data = _make_wave_bytes()
    with wave.Wave_read(io.BytesIO(data)) as w:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert w.getmarkers() is None

def test_read_getmark_raises_s0_28():
    data = _make_wave_bytes()
    with wave.Wave_read(io.BytesIO(data)) as w:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error, match='no marks'):
                w.getmark(0)

def test_read_context_manager_closes_s0_29():
    data = _make_wave_bytes()
    with wave.Wave_read(io.BytesIO(data)) as w:
        pass
    assert w._file is None

def test_read_from_filename_s0_30(tmp_path):
    p = tmp_path / 'test.wav'
    p.write_bytes(_make_wave_bytes(nframes=4))
    with wave.open(str(p), 'rb') as w:
        assert w.getnframes() == 4

def test_read_from_filename_error_closes_s0_31(tmp_path):
    p = tmp_path / 'bad.wav'
    p.write_bytes(b'XXXX' + struct.pack('<L', 4) + b'WAVE')
    with pytest.raises(wave.Error):
        wave.open(str(p), 'rb')

def test_write_setnchannels_bad_s0_32():
    w = _make_writer()
    try:
        with pytest.raises(wave.Error, match='bad # of channels'):
            w.setnchannels(0)
    finally:
        w.close()

def test_write_setsampwidth_bad_s0_33():
    w = _make_writer()
    try:
        with pytest.raises(wave.Error, match='bad sample width'):
            w.setsampwidth(0)
        with pytest.raises(wave.Error, match='bad sample width'):
            w.setsampwidth(5)
    finally:
        w.close()

def test_write_setframerate_bad_s0_34():
    w = _make_writer()
    try:
        with pytest.raises(wave.Error, match='bad frame rate'):
            w.setframerate(0)
        with pytest.raises(wave.Error, match='bad frame rate'):
            w.setframerate(-1)
    finally:
        w.close()

def test_write_setcomptype_unsupported_s0_35():
    w = _make_writer()
    try:
        with pytest.raises(wave.Error, match='unsupported compression'):
            w.setcomptype('ULAW', 'u-law')
    finally:
        w.close()

def test_write_getters_before_set_s0_36():
    w = wave.Wave_write(io.BytesIO())
    try:
        with pytest.raises(wave.Error, match='number of channels not set'):
            w.getnchannels()
        with pytest.raises(wave.Error, match='sample width not set'):
            w.getsampwidth()
        with pytest.raises(wave.Error, match='frame rate not set'):
            w.getframerate()
        with pytest.raises(wave.Error, match='not all parameters set'):
            w.getparams()
    finally:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.close()

def test_write_change_params_after_data_s0_37():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00')
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setnchannels(2)
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setsampwidth(1)
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setframerate(16000)
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setnframes(10)
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setcomptype('NONE', 'x')
        with pytest.raises(wave.Error, match='cannot change parameters'):
            w.setparams((1, 2, 8000, 0, 'NONE', 'x'))

def test_write_ensure_header_missing_channels_s0_38():
    w = wave.Wave_write(io.BytesIO())
    try:
        with pytest.raises(wave.Error, match='# channels not specified'):
            w.writeframes(b'')
    finally:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.close()

def test_write_ensure_header_missing_sampwidth_s0_39():
    w = wave.Wave_write(io.BytesIO())
    try:
        w.setnchannels(1)
        with pytest.raises(wave.Error, match='sample width not specified'):
            w.writeframes(b'')
    finally:
        w.setsampwidth(2)
        w.setframerate(8000)
        w.close()

def test_write_ensure_header_missing_framerate_s0_40():
    w = wave.Wave_write(io.BytesIO())
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        with pytest.raises(wave.Error, match='sampling rate not specified'):
            w.writeframes(b'')
    finally:
        w.setframerate(8000)
        w.close()

def test_write_setmark_raises_s0_41():
    w = _make_writer()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error, match='setmark'):
                w.setmark(0, 0, 'x')
    finally:
        w.close()

def test_write_getmark_raises_s0_42():
    w = _make_writer()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error, match='no marks'):
                w.getmark(0)
    finally:
        w.close()

def test_write_getmarkers_returns_none_s0_43():
    w = _make_writer()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert w.getmarkers() is None
    finally:
        w.close()

def test_write_setframerate_rounds_s0_44():
    w = _make_writer()
    try:
        w.setframerate(8000.6)
        assert w.getframerate() == 8001
    finally:
        w.close()

def test_write_setparams_and_getparams_s0_45():
    w = _make_writer()
    try:
        w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
        p = w.getparams()
        assert p.nchannels == 2
        assert p.sampwidth == 2
        assert p.framerate == 44100
        assert p.comptype == 'NONE'
    finally:
        w.close()

def test_write_tell_tracks_frames_s0_46():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 3)
        assert w.tell() == 3

def test_write_writeframesraw_memoryview_s0_47():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframesraw(memoryview(b'\x00\x00' * 2))
        assert w.tell() == 2

def test_write_roundtrip_via_file_s0_48(tmp_path):
    p = tmp_path / 'out.wav'
    with wave.open(str(p), 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b'\x01\x02\x03\x04' * 5)
    with wave.open(str(p), 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 2
        assert r.getframerate() == 22050
        assert r.getnframes() == 5
        assert r.readframes(5) == b'\x01\x02\x03\x04' * 5

def test_write_close_idempotent_s0_49():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x00')
    w.close()
    w.close()

def test_open_invalid_mode_s0_50():
    with pytest.raises(wave.Error, match='mode must be'):
        wave.open(io.BytesIO(), 'x')

def test_open_mode_from_file_attribute_s0_51():
    data = _make_wave_bytes()
    f = io.BytesIO(data)
    f.mode = 'rb'
    w = wave.open(f)
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_default_mode_is_rb_s0_52():
    data = _make_wave_bytes()
    w = wave.open(io.BytesIO(data))
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_write_mode_s0_53():
    buf = io.BytesIO()
    w = wave.open(buf, 'wb')
    assert isinstance(w, wave.Wave_write)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()

def test_byteswap_width_2_s0_54():
    assert wave._byteswap(b'\x01\x02\x03\x04', 2) == b'\x02\x01\x04\x03'

def test_byteswap_width_4_s0_55():
    assert wave._byteswap(b'\x01\x02\x03\x04', 4) == b'\x04\x03\x02\x01'

def test_byteswap_empty_s0_56():
    assert wave._byteswap(b'', 2) == b''

# === Segment 1 ===
import io
import struct
import wave

def _make_wave_bytes_s1(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_setpos_after_readframes_triggers_pos_branch_s1_1():
    data = b'\x01\x02' * 8
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=2, framerate=8000, nframes=8, data=data)
    f = io.BytesIO(raw)
    w = wave.Wave_read(f)
    try:
        frames = w.readframes(4)
        assert len(frames) == 8
        w.setpos(2)
        assert w.tell() == 2
    finally:
        w.close()

# === Segment 2 ===
import io
import wave

def test_writeframes_exact_length_triggers_datawritten_check_s2_1():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    nframes = 4
    w.setnframes(nframes)
    data = b'\x00' * (nframes * w.getnchannels() * w.getsampwidth())
    w.writeframes(data)
    assert w._datawritten == w._datalength
    w.close()

# === Segment 3 ===
import io
import wave
import pytest

class _NoSeekFile:
    """A file-like object that supports read but not seek."""

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def tell(self):
        return self._pos

    def seek(self, *args, **kwargs):
        raise OSError('cannot seek')

def test_chunk_seek_raises_oserror_s3_1():
    data = b'RIFF' + 8 .to_bytes(4, 'little') + b'abcdefgh'
    f = _NoSeekFile(data)
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(OSError, match='cannot seek'):
        c.seek(0)

# === Segment 4 ===
import io
import struct
import wave

def test_chunk_skip_after_close_raises_valueerror_s4_1():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    try:
        c.skip()
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError')

# === Segment 5 ===
import io
import struct
import wave

def _make_wave_bytes_s5(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_rewind_data_chunk_seeks_to_zero_s5_1():
    wav_bytes = _make_wave_bytes_s5(nframes=8)
    f = io.BytesIO(wav_bytes)
    w = wave.Wave_read(f)
    first = w.readframes(4)
    assert len(first) == 4 * 1 * 2
    w.rewind()
    again = w.readframes(4)
    assert again == first
    w.close()

# === Segment 6 ===
import io
import struct
import wave

def _make_wave_bytes_s6(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_setpos_seeks_data_chunk_s6_1():
    wav_bytes = _make_wave_bytes_s6(nframes=8)
    f = io.BytesIO(wav_bytes)
    w = wave.Wave_read(f)
    first = w.readframes(4)
    assert len(first) == 4 * 1 * 2
    w.setpos(0)
    again = w.readframes(4)
    assert again == first
    w.setpos(2)
    third = w.readframes(2)
    assert third == first[4:8]
    w.close()

# === Segment 7 ===
import io
import struct
import wave

def _make_wave_bytes_s7(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_unknown_extended_format_s7_1():
    sampwidth = 2
    fmt_tag = wave.WAVE_FORMAT_EXTENSIBLE
    subformat_guid = struct.pack('<IHH8s', 1, 0, 16, b'\x80\x00\x00\xaa\x008\x9bq')
    extra_fmt = struct.pack('<HHL', 22, sampwidth * 8, 0) + subformat_guid
    raw = _make_wave_bytes_s7(fmt_tag=fmt_tag, extra_fmt=extra_fmt)
    f = io.BytesIO(raw)
    with wave.open(f, 'rb') as w:
        assert w.getcomptype() == 'unknown'
        assert w.getcompname() == 'unknown extended format'

# === Segment 8 ===
import io
import struct
import wave
import pytest

def _make_wave_bytes_s8(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_wave_write_close_raises_when_params_not_set_s8_1():
    """Execute the `raise` on line 456 of wave.py.

    Wave_write.close() raises an exception when the number of channels,
    sample width, or frame rate has not been set.  We construct a
    Wave_write without setting any parameters and call close() to hit
    the raise statement.
    """
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(Exception):
        w.close()

# === Segment 9 ===
import io
import wave

def test_getcomptype_returns_comptype_s9_1():
    w = wave.Wave_read.__new__(wave.Wave_read)
    w._comptype = b'NONE'
    assert w.getcomptype() == b'NONE'

# === Segment 10 ===
import io
import struct
import wave

def _make_wave_bytes_s10(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_readframes_triggers_convert_s10_1():
    raw = bytes([0, 64, 128, 192, 255, 1, 2, 3])
    wav = _make_wave_bytes_s10(nchannels=1, sampwidth=1, framerate=8000, nframes=len(raw), data=raw)
    w = wave.open(io.BytesIO(wav), 'rb')
    try:
        assert w.getsampwidth() == 1
        frames = w.readframes(len(raw))
        expected = bytes((b - 128 & 255 for b in raw))
        assert frames == expected
    finally:
        w.close()

def test_readframes_convert_via_readframes_after_read_s10_2():
    raw = bytes(range(0, 16))
    wav = _make_wave_bytes_s10(nchannels=1, sampwidth=1, framerate=8000, nframes=len(raw), data=raw)
    w = wave.open(io.BytesIO(wav), 'rb')
    try:
        first = w.readframes(4)
        second = w.readframes(4)
        expected_first = bytes((b - 128 & 255 for b in raw[:4]))
        expected_second = bytes((b - 128 & 255 for b in raw[4:8]))
        assert first == expected_first
        assert second == expected_second
    finally:
        w.close()

# === Segment 11 ===
import io
import struct
import wave

def _make_wave_bytes_s11(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_patchheader_executes_line_590_s11_1():
    raw = _make_wave_bytes_s11()
    f = io.BytesIO(raw)
    w = wave.Wave_read(f)
    w.getnchannels()
    w.getsampwidth()
    w.getframerate()
    w.getnframes()
    w.rewind()
    ww = wave.Wave_write(f)
    ww.setnchannels(1)
    ww.setsampwidth(2)
    ww.setframerate(8000)
    ww.setnframes(4)
    f.seek(0)
    ww.close()
    f.seek(0)
    header = f.read(44)
    assert header[:4] == b'RIFF'
    assert header[8:12] == b'WAVE'
    assert header[12:16] == b'fmt '
    assert header[36:40] == b'data'

# === Segment 12 ===
import io
import struct
import wave

def test_form_length_pos_reset_on_second_fmt_chunk_s12_1():
    """Line 629: a second 'fmt ' chunk resets _form_length_pos to None."""
    fmt_body = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000 * 2, 2)
    fmt_body += struct.pack('<H', 16)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data = b'\x00' * 8
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    body = b'WAVE' + fmt_chunk + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    w = wave.Wave_read(io.BytesIO(raw))
    try:
        assert w._form_length_pos is None
    finally:
        w.close()

# === Segment 13 ===
import io
import struct
import wave

def _make_wave_bytes_s13(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data=None, include_fmt=True, include_data=True, riff_id=b'RIFF', wave_id=b'WAVE'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b''
    if include_fmt:
        chunks += b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
        if len(fmt_body) & 1:
            chunks += b'\x00'
    if include_data:
        chunks += b'data' + struct.pack('<L', len(data)) + data
        if len(data) & 1:
            chunks += b'\x00'
    body = wave_id + chunks
    return riff_id + struct.pack('<L', len(body)) + body

def test_patchheader_executes_line_644_s13_1():
    raw = _make_wave_bytes_s13()
    f = io.BytesIO(raw)
    w = wave.Wave_read(f)
    w.getnchannels()
    w.getsampwidth()
    w.getframerate()
    w.getnframes()
    w.rewind()
    ww = wave.Wave_write(f)
    ww.setnchannels(1)
    ww.setsampwidth(2)
    ww.setframerate(8000)
    ww.setnframes(4)
    f.seek(0)
    ww.close()
    f.seek(0)
    header = f.read(44)
    assert header[:4] == b'RIFF'
    assert header[8:12] == b'WAVE'
    assert header[12:16] == b'fmt '
    assert header[36:40] == b'data'

def test_patchheader_returns_early_when_not_seekable_s13_2():

    class NonSeekable(io.RawIOBase):

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def readable(self):
            return True

        def writable(self):
            return True

        def seekable(self):
            return False

        def read(self, n=-1):
            return self._buf.read(n)

        def write(self, b):
            return self._buf.write(b)

        def tell(self):
            return self._buf.tell()

        def seek(self, *args, **kwargs):
            raise io.UnsupportedOperation('seek')
    raw = _make_wave_bytes_s13()
    f = NonSeekable(raw)
    ww = wave.Wave_write(f)
    ww.setnchannels(1)
    ww.setsampwidth(2)
    ww.setframerate(8000)
    ww.setnframes(4)
    ww.writeframes(b'\x00' * 8)
    ww.close()
