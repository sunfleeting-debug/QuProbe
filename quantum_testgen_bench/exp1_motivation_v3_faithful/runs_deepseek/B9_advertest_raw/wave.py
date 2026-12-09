# === Segment 0 ===
import io
import os
import struct
import sys
import tempfile
import warnings
import pytest
import wave

def make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=10, data=None, fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data_chunk_id=b'data'):
    """Build a minimal valid WAVE file as bytes."""
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    framesize = nchannels * sampwidth
    datalength = len(data)
    fmt_payload = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, framesize) + struct.pack('<H', sampwidth * 8)
    fmt_payload += extra_fmt
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) & 1:
        fmt_chunk += b'\x00'
    data_chunk = data_chunk_id + struct.pack('<L', datalength) + data
    if datalength & 1:
        data_chunk += b'\x00'
    body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<L', len(body)) + body

def make_extensible_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=10, subformat=None):
    if subformat is None:
        subformat = wave.KSDATAFORMAT_SUBTYPE_PCM
    data = b'\x00' * (nframes * nchannels * sampwidth)
    framesize = nchannels * sampwidth
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, nchannels, framerate, nchannels * framerate * sampwidth, framesize)
    fmt_payload += struct.pack('<H', sampwidth * 8)
    fmt_payload += struct.pack('<HHL', 22, sampwidth * 8, 0)
    fmt_payload += subformat
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) & 1:
        fmt_chunk += b'\x00'
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    if len(data) & 1:
        data_chunk += b'\x00'
    body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<L', len(body)) + body

def safe_close_writer(w):
    """Close a Wave_write, ignoring errors from incomplete params."""
    try:
        w.close()
    except wave.Error:
        pass

def test_byteswap_2byte_s0_1():
    assert wave._byteswap(b'\x01\x02\x03\x04', 2) == b'\x02\x01\x04\x03'

def test_byteswap_4byte_s0_2():
    assert wave._byteswap(b'\x01\x02\x03\x04', 4) == b'\x04\x03\x02\x01'

def test_byteswap_1byte_s0_3():
    assert wave._byteswap(b'\x01\x02\x03', 1) == b'\x01\x02\x03'

def test_byteswap_empty_s0_4():
    assert wave._byteswap(b'', 2) == b''

def test_chunk_reads_name_and_size_s0_5():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 100) + b'xxxx')
    c = wave._Chunk(f, bigendian=False)
    assert c.getname() == b'RIFF'
    assert c.chunksize == 100

def test_chunk_bigendian_s0_6():
    f = io.BytesIO(b'RIFF' + struct.pack('>L', 100) + b'xxxx')
    c = wave._Chunk(f, bigendian=True)
    assert c.chunksize == 100

def test_chunk_inclheader_s0_7():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 100) + b'xxxx')
    c = wave._Chunk(f, bigendian=False, inclheader=True)
    assert c.chunksize == 92

def test_chunk_short_name_raises_eof_s0_8():
    f = io.BytesIO(b'RIF')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_short_size_raises_eof_s0_9():
    f = io.BytesIO(b'RIFF' + b'\x01\x02')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_read_returns_data_s0_10():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    assert c.read(4) == b'abcd'
    assert c.read(4) == b''

def test_chunk_read_partial_s0_11():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    assert c.read(2) == b'ab'
    assert c.read(2) == b'cd'

def test_chunk_read_align_odd_s0_12():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 3) + b'abc' + b'X' + b'ZZZZ')
    c = wave._Chunk(f, bigendian=False, align=True)
    assert c.read(3) == b'abc'
    assert f.read(1) == b'Z'

def test_chunk_read_align_odd_no_align_s0_13():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 3) + b'abc' + b'X' + b'ZZZZ')
    c = wave._Chunk(f, bigendian=False, align=False)
    assert c.read(3) == b'abc'
    assert f.read(1) == b'X'

def test_chunk_read_closed_raises_s0_14():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)

def test_chunk_tell_s0_15():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    assert c.tell() == 0
    c.read(2)
    assert c.tell() == 2

def test_chunk_tell_closed_raises_s0_16():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.tell()

def test_chunk_seek_absolute_s0_17():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.seek(2)
    assert c.tell() == 2
    assert c.read(2) == b'cd'

def test_chunk_seek_relative_s0_18():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.read(1)
    c.seek(1, 1)
    assert c.tell() == 2

def test_chunk_seek_from_end_s0_19():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.seek(-1, 2)
    assert c.tell() == 3

def test_chunk_seek_out_of_range_s0_20():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(RuntimeError):
        c.seek(5)
    with pytest.raises(RuntimeError):
        c.seek(-1)

def test_chunk_seek_closed_raises_s0_21():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0)

def test_chunk_skip_seekable_s0_22():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd' + b'ZZZZ')
    c = wave._Chunk(f, bigendian=False)
    c.skip()
    assert f.read(1) == b'Z'

def test_chunk_skip_odd_align_s0_23():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 3) + b'abc' + b'X' + b'ZZZZ')
    c = wave._Chunk(f, bigendian=False, align=True)
    c.skip()
    assert f.read(1) == b'Z'

def test_chunk_skip_closed_raises_s0_24():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.skip()

def test_chunk_close_idempotent_s0_25():
    f = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    c.close()
    c.close()

def test_chunk_not_seekable_s0_26():

    class NoSeek:

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n=-1):
            if n < 0:
                n = len(self._data) - self._pos
            out = self._data[self._pos:self._pos + n]
            self._pos += len(out)
            return out

        def tell(self):
            raise OSError('no tell')
    f = NoSeek(b'RIFF' + struct.pack('<L', 4) + b'abcd')
    c = wave._Chunk(f, bigendian=False)
    assert c.seekable is False
    with pytest.raises(OSError):
        c.seek(0)

def test_wave_read_basic_params_s0_27():
    data = make_wave_bytes(nchannels=2, sampwidth=2, framerate=44100, nframes=5)
    w = wave.Wave_read(io.BytesIO(data))
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    assert w.getnframes() == 5
    assert w.getcomptype() == 'NONE'
    assert w.getcompname() == 'not compressed'
    w.close()

def test_wave_read_getparams_s0_28():
    data = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=3)
    w = wave.Wave_read(io.BytesIO(data))
    p = w.getparams()
    assert p.nchannels == 1
    assert p.sampwidth == 1
    assert p.framerate == 8000
    assert p.nframes == 3
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'
    w.close()

def test_wave_read_readframes_s0_29():
    payload = b'\x01\x02\x03\x04\x05\x06\x07\x08'
    data = make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4, data=payload)
    w = wave.Wave_read(io.BytesIO(data))
    assert w.readframes(2) == payload[:4]
    assert w.readframes(2) == payload[4:]
    assert w.readframes(1) == b''
    w.close()

def test_wave_read_readframes_zero_s0_30():
    data = make_wave_bytes(nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    assert w.readframes(0) == b''
    w.close()

def test_wave_read_tell_and_setpos_s0_31():
    payload = b'\x00' * 16
    data = make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=8, data=payload)
    w = wave.Wave_read(io.BytesIO(data))
    assert w.tell() == 0
    w.readframes(2)
    assert w.tell() == 2
    w.setpos(0)
    assert w.tell() == 0
    w.close()

def test_wave_read_setpos_out_of_range_s0_32():
    data = make_wave_bytes(nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    with pytest.raises(wave.Error):
        w.setpos(-1)
    with pytest.raises(wave.Error):
        w.setpos(5)
    w.close()

def test_wave_read_rewind_s0_33():
    payload = b'\x00' * 16
    data = make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=8, data=payload)
    w = wave.Wave_read(io.BytesIO(data))
    w.readframes(4)
    assert w.tell() == 4
    w.rewind()
    assert w.tell() == 0
    w.close()

def test_wave_read_getfp_s0_34():
    data = make_wave_bytes()
    bio = io.BytesIO(data)
    w = wave.Wave_read(bio)
    assert w.getfp() is not None
    w.close()

def test_wave_read_not_riff_s0_35():
    data = b'XXXX' + struct.pack('<L', 4) + b'WAVE'
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_not_wave_s0_36():
    data = b'RIFF' + struct.pack('<L', 4) + b'XXXX'
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_missing_fmt_s0_37():
    body = b'WAVE' + b'data' + struct.pack('<L', 0)
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_data_before_fmt_s0_38():
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + data_chunk
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_unknown_format_s0_39():
    data = make_wave_bytes(fmt_tag=4660)
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_bad_sample_width_s0_40():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1) + struct.pack('<H', 0)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_bad_nchannels_s0_41():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 0, 8000, 8000, 1) + struct.pack('<H', 16)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_extensible_pcm_s0_42():
    data = make_extensible_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    assert w.getnchannels() == 1
    assert w.getsampwidth() == 2
    w.close()

def test_wave_read_extensible_unknown_subformat_s0_43():
    bad_subformat = b'\x00' * 16
    data = make_extensible_wave_bytes(subformat=bad_subformat)
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(data))

def test_wave_read_from_filename_s0_44(tmp_path):
    data = make_wave_bytes(nframes=4)
    p = tmp_path / 'test.wav'
    p.write_bytes(data)
    w = wave.Wave_read(str(p))
    assert w.getnframes() == 4
    w.close()

def test_wave_read_context_manager_s0_45():
    data = make_wave_bytes(nframes=4)
    with wave.Wave_read(io.BytesIO(data)) as w:
        assert w.getnframes() == 4

def test_wave_read_close_idempotent_s0_46():
    data = make_wave_bytes(nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    w.close()
    w.close()

def test_wave_read_getmarkers_deprecated_s0_47():
    data = make_wave_bytes(nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert w.getmarkers() is None
    w.close()

def test_wave_read_getmark_deprecated_s0_48():
    data = make_wave_bytes(nframes=4)
    w = wave.Wave_read(io.BytesIO(data))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error):
            w.getmark(0)
    w.close()

def test_wave_read_skips_unknown_chunks_s0_49():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 16000, 2) + struct.pack('<H', 16)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    junk_chunk = b'JUNK' + struct.pack('<L', 4) + b'junk'
    data_chunk = b'data' + struct.pack('<L', 4) + b'\x00\x00\x00\x00'
    body = b'WAVE' + fmt_chunk + junk_chunk + data_chunk
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    w = wave.Wave_read(io.BytesIO(data))
    assert w.getnframes() == 2
    w.close()

def test_wave_write_basic_roundtrip_s0_50():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    assert r.getframerate() == 8000
    assert r.getnframes() == 2
    assert r.readframes(2) == b'\x01\x02\x03\x04'
    r.close()

def test_wave_write_setparams_s0_51():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    w.close()

def test_wave_write_getparams_s0_52():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    p = w.getparams()
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 8000
    w.close()

def test_wave_write_getparams_incomplete_s0_53():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.getparams()
    safe_close_writer(w)

def test_wave_write_bad_nchannels_s0_54():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.setnchannels(0)
    safe_close_writer(w)

def test_wave_write_bad_sampwidth_s0_55():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.setsampwidth(0)
    with pytest.raises(wave.Error):
        w.setsampwidth(5)
    safe_close_writer(w)

def test_wave_write_bad_framerate_s0_56():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.setframerate(0)
    with pytest.raises(wave.Error):
        w.setframerate(-1)
    safe_close_writer(w)

def test_wave_write_bad_comptype_s0_57():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.setcomptype('MP3', 'mp3')
    safe_close_writer(w)

def test_wave_write_change_after_data_s0_58():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00')
    with pytest.raises(wave.Error):
        w.setnchannels(2)
    with pytest.raises(wave.Error):
        w.setsampwidth(1)
    with pytest.raises(wave.Error):
        w.setframerate(16000)
    with pytest.raises(wave.Error):
        w.setnframes(10)
    with pytest.raises(wave.Error):
        w.setcomptype('NONE', 'x')
    with pytest.raises(wave.Error):
        w.setparams((1, 2, 8000, 0, 'NONE', 'x'))
    w.close()

def test_wave_write_getnchannels_unset_s0_59():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.getnchannels()
    safe_close_writer(w)

def test_wave_write_getsampwidth_unset_s0_60():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.getsampwidth()
    safe_close_writer(w)

def test_wave_write_getframerate_unset_s0_61():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with pytest.raises(wave.Error):
        w.getframerate()
    safe_close_writer(w)

def test_wave_write_tell_s0_62():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    assert w.tell() == 0
    w.writeframes(b'\x00\x00\x00\x00')
    assert w.tell() == 2
    w.close()

def test_wave_write_getnframes_s0_63():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00\x00\x00')
    assert w.getnframes() == 2
    w.close()

def test_wave_write_missing_channels_s0_64():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setsampwidth(2)
    w.setframerate(8000)
    with pytest.raises(wave.Error):
        w.writeframes(b'\x00\x00')
    safe_close_writer(w)

def test_wave_write_missing_sampwidth_s0_65():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setnchannels(1)
    w.setframerate(8000)
    with pytest.raises(wave.Error):
        w.writeframes(b'\x00\x00')
    safe_close_writer(w)

def test_wave_write_missing_framerate_s0_66():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setnchannels(1)
    w.setsampwidth(2)
    with pytest.raises(wave.Error):
        w.writeframes(b'\x00\x00')
    safe_close_writer(w)

def test_wave_write_writeframesraw_s0_67():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframesraw(b'\x00\x00\x00\x00')
    assert w.tell() == 2
    w.close()

def test_wave_write_memoryview_s0_68():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(memoryview(b'\x00\x00\x00\x00'))
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 2
    r.close()

def test_wave_write_bytearray_s0_69():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(bytearray(b'\x00\x00\x00\x00'))
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 2
    r.close()

def test_wave_write_setnframes_s0_70():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 4, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00\x00\x00')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 2
    r.close()

def test_wave_write_to_filename_s0_71(tmp_path):
    p = tmp_path / 'out.wav'
    w = wave.Wave_write(str(p))
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    r = wave.Wave_read(str(p))
    assert r.getnframes() == 2
    assert r.readframes(2) == b'\x01\x02\x03\x04'
    r.close()

def test_wave_write_context_manager_s0_72():
    bio = io.BytesIO()
    with wave.Wave_write(bio) as w:
        w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
        w.writeframes(b'\x00\x00')
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 1
    r.close()

def test_wave_write_close_idempotent_s0_73():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.close()
    w.close()

def test_wave_write_setmark_deprecated_s0_74():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error):
            w.setmark(0, 0, 'x')
    safe_close_writer(w)

def test_wave_write_getmark_deprecated_s0_75():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error):
            w.getmark(0)
    safe_close_writer(w)

def test_wave_write_getmarkers_deprecated_s0_76():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert w.getmarkers() is None
    safe_close_writer(w)

def test_wave_write_getcomptype_s0_77():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    assert w.getcomptype() == 'NONE'
    assert w.getcompname() == 'not compressed'
    w.close()

def test_wave_write_framerate_rounding_s0_78():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    safe_close_writer(w)

def test_open_read_mode_s0_79():
    data = make_wave_bytes(nframes=4)
    bio = io.BytesIO(data)
    w = wave.open(bio, 'rb')
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_read_mode_r_s0_80():
    data = make_wave_bytes(nframes=4)
    bio = io.BytesIO(data)
    w = wave.open(bio, 'r')
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_write_mode_s0_81():
    bio = io.BytesIO()
    w = wave.open(bio, 'wb')
    assert isinstance(w, wave.Wave_write)
    safe_close_writer(w)

def test_open_write_mode_w_s0_82():
    bio = io.BytesIO()
    w = wave.open(bio, 'w')
    assert isinstance(w, wave.Wave_write)
    safe_close_writer(w)

def test_open_invalid_mode_s0_83():
    bio = io.BytesIO()
    with pytest.raises(wave.Error):
        wave.open(bio, 'x')

def test_open_default_mode_from_file_s0_84():
    data = make_wave_bytes(nframes=4)
    bio = io.BytesIO(data)
    bio.mode = 'rb'
    w = wave.open(bio)
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_default_mode_no_mode_attr_s0_85():
    data = make_wave_bytes(nframes=4)
    bio = io.BytesIO(data)
    w = wave.open(bio)
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_filename_read_s0_86(tmp_path):
    data = make_wave_bytes(nframes=4)
    p = tmp_path / 'in.wav'
    p.write_bytes(data)
    w = wave.open(str(p), 'rb')
    assert isinstance(w, wave.Wave_read)
    w.close()

def test_open_filename_write_s0_87(tmp_path):
    p = tmp_path / 'out.wav'
    w = wave.open(str(p), 'wb')
    assert isinstance(w, wave.Wave_write)
    safe_close_writer(w)

def test_error_is_exception_s0_88():
    assert issubclass(wave.Error, Exception)

def test_error_instantiation_s0_89():
    e = wave.Error('msg')
    assert str(e) == 'msg'

def test_wave_params_fields_s0_90():
    p = wave._wave_params(1, 2, 3, 4, 'NONE', 'not compressed')
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 3
    assert p.nframes == 4
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'

@pytest.mark.parametrize('sampwidth', [1, 2, 3, 4])
def test_wave_roundtrip_sampwidths_s0_91(sampwidth):
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, sampwidth, 8000, 0, 'NONE', 'not compressed'))
    payload = bytes(range(sampwidth * 4))
    w.writeframes(payload)
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getsampwidth() == sampwidth
    assert r.getnframes() == 4
    assert r.readframes(4) == payload
    r.close()

@pytest.mark.parametrize('nchannels', [1, 2, 4])
def test_wave_roundtrip_channels_s0_92(nchannels):
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((nchannels, 2, 8000, 0, 'NONE', 'not compressed'))
    payload = b'\x00' * (nchannels * 2 * 3)
    w.writeframes(payload)
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnchannels() == nchannels
    assert r.getnframes() == 3
    r.close()

def test_wave_roundtrip_odd_data_length_s0_93():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 3
    assert r.readframes(3) == b'\x01\x02\x03'
    r.close()

def test_wave_roundtrip_empty_data_s0_94():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    assert r.getnframes() == 0
    assert r.readframes(1) == b''
    r.close()

# === Segment 1 ===
import io
import wave

def test_chunk_seek_to_chunksize_boundary_allowed_s1_1():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    chunk = r._data_chunk
    chunk.seek(chunk.chunksize)
    assert chunk.tell() == chunk.chunksize
    r.close()

# === Segment 2 ===
import io
import wave

def test_chunk_read_at_exact_chunksize_returns_empty_s2_1():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    chunk = r._data_chunk
    data = chunk.read(chunk.chunksize)
    assert data == b'\x01\x02\x03\x04'
    assert chunk.tell() == chunk.chunksize
    chunk.seek(chunk.chunksize)
    assert chunk.tell() == chunk.chunksize
    r.close()

# === Segment 3 ===
import io
import wave

def test_chunk_read_size_equal_remaining_does_not_trigger_align_padding_s3_1():
    bio = io.BytesIO()
    w = wave.Wave_write(bio)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03')
    w.close()
    bio.seek(0)
    r = wave.Wave_read(bio)
    chunk = r._data_chunk
    assert chunk.chunksize == 3
    assert chunk.chunksize & 1
    data = chunk.read(chunk.chunksize)
    assert data == b'\x01\x02\x03'
    assert chunk.tell() == chunk.chunksize + 1
    r.close()

# === Segment 4 ===
import io
import struct
import wave

def test_chunk_read_odd_chunksize_consumes_pad_byte_s4_1():
    data = b'\x01\x02\x03\x04\x05'
    pad = b'\x00'
    fmt = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data + pad
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    bio = io.BytesIO(riff)
    r = wave.Wave_read(bio)
    chunk = r._data_chunk
    assert chunk.chunksize == 5
    assert chunk.chunksize & 1
    assert not chunk.chunksize & 2
    got = chunk.read(chunk.chunksize)
    assert got == data
    assert chunk.tell() == chunk.chunksize + 1
    r.close()

# === Segment 5 ===
import io
import struct
import wave

def test_chunk_skip_uses_8192_chunk_size_s5_1():
    data = b'\x00' * 20000
    fmt = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body

    class NonSeekable(io.RawIOBase):

        def __init__(self, buf):
            self._buf = io.BytesIO(buf)
            self.read_sizes = []

        def readable(self):
            return True

        def read(self, n=-1):
            self.read_sizes.append(n)
            return self._buf.read(n)

        def seekable(self):
            return False

        def tell(self):
            raise OSError('not seekable')
    f = NonSeekable(riff)
    r = wave.Wave_read(f)
    chunk = r._data_chunk
    assert chunk.chunksize == 20000
    chunk.seekable = False
    f.read_sizes = []
    chunk.skip()
    assert f.read_sizes[0] == 8192, f.read_sizes
    r.close()

# === Segment 6 ===
import io
import struct
import wave

def test_nframes_is_integer_floor_division_s6_1():
    nchannels = 2
    sampwidth = 2
    framerate = 8000
    data = b'\x00' * 10
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        assert r.getnframes() == 2
        assert isinstance(r.getnframes(), int)
    finally:
        r.close()

# === Segment 7 ===
import io
import struct
import wave

def test_setpos_allows_position_equal_to_nframes_s7_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 4
    data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        assert r.getnframes() == nframes
        r.setpos(nframes)
        assert r.tell() == nframes
    finally:
        r.close()

# === Segment 8 ===
import io
import struct
import wave

def test_readframes_negative_returns_empty_only_for_zero_s8_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 4
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        assert r.readframes(0) == b''
        result = r.readframes(-1)
        assert result == data, 'readframes(-1) should return the data on the original code, but got %r' % (result,)
    finally:
        r.close()

# === Segment 9 ===
import io
import struct
import wave

def test_chunk_read_at_exact_chunksize_returns_empty_s9_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(chunk.chunksize)
        assert first == data
        assert chunk.tell() == chunk.chunksize
        second = chunk.read(1)
        assert second == b'', 'read() past the end of a fully-read chunk must return b"", got %r' % (second,)
    finally:
        r.close()

# === Segment 10 ===
import io
import struct
import wave

def test_chunk_read_size_equal_to_remaining_returns_full_remaining_s10_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(2)
        assert first == data[:2]
        assert chunk.tell() == 2
        second = chunk.read(2)
        assert second == data[2:], 'read() with size equal to remaining bytes must return the full remaining data, got %r' % (second,)
    finally:
        r.close()

# === Segment 11 ===
import io
import struct
import wave

def test_chunk_read_size_greater_than_remaining_clamps_to_remaining_s11_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(1)
        assert first == data[:1]
        assert chunk.tell() == 1
        second = chunk.read(10)
        assert second == data[1:], 'read() with size greater than remaining bytes must be clamped to the remaining chunk bytes, got %r' % (second,)
        assert len(second) == 3
    finally:
        r.close()

# === Segment 12 ===
import io
import struct
import wave

def test_chunk_read_size_negative_uses_remaining_not_sum_s12_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(1)
        assert first == data[:1]
        assert chunk.tell() == 1
        second = chunk.read(-1)
        assert second == data[1:], 'read(-1) must return all remaining bytes, got %r' % (second,)
        assert chunk.tell() == 4
    finally:
        r.close()

# === Segment 13 ===
import io
import struct
import wave

def test_chunk_read_negative_size_uses_remaining_not_sum_s13_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(1)
        assert first == data[:1]
        assert chunk.tell() == 1
        second = chunk.read(-1)
        assert second == data[1:], 'read(-1) must return all remaining bytes, got %r' % (second,)
        assert chunk.tell() == 4
    finally:
        r.close()

# === Segment 14 ===
import io
import struct
import wave

def test_chunk_read_negative_size_uses_remaining_not_product_s14_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        chunk = r._data_chunk
        first = chunk.read(1)
        assert first == data[:1]
        assert chunk.tell() == 1
        second = chunk.read(-1)
        assert second == data[1:], 'read(-1) must return all remaining bytes, got %r' % (second,)
        assert chunk.tell() == 4
    finally:
        r.close()

# === Segment 15 ===
import io
import struct
import wave

def test_chunk_skip_raises_eof_error_on_truncated_stream_s15_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', 100) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body

    class NonSeekable(io.BytesIO):

        def seekable(self):
            return False

        def seek(self, *args, **kwargs):
            raise OSError('not seekable')
    r = wave.Wave_read(NonSeekable(riff))
    try:
        chunk = r._data_chunk
        chunk.seekable = False
        chunk.read(4)
        try:
            chunk.skip()
        except EOFError:
            pass
        else:
            raise AssertionError('skip() on a truncated non-seekable chunk must raise EOFError')
    finally:
        r.close()

# === Segment 16 ===
import io
import struct
import wave

def test_chunk_skip_raises_eof_error_not_value_error_on_truncated_stream_s16_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', 100) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body

    class NonSeekable(io.BytesIO):

        def seekable(self):
            return False

        def seek(self, *args, **kwargs):
            raise OSError('not seekable')
    r = wave.Wave_read(NonSeekable(riff))
    try:
        chunk = r._data_chunk
        chunk.seekable = False
        chunk.read(4)
        try:
            chunk.skip()
        except EOFError:
            pass
        except ValueError as exc:
            raise AssertionError('skip() on a truncated non-seekable chunk must raise EOFError, not ValueError: %r' % (exc,))
        else:
            raise AssertionError('skip() on a truncated non-seekable chunk must raise EOFError')
    finally:
        r.close()

# === Segment 17 ===
import io
import struct
import wave

def test_chunk_skip_raises_eof_error_on_truncated_non_seekable_chunk_s17_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', 100) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body

    class NonSeekable(io.BytesIO):

        def seekable(self):
            return False

        def seek(self, *args, **kwargs):
            raise OSError('not seekable')
    r = wave.Wave_read(NonSeekable(riff))
    try:
        chunk = r._data_chunk
        chunk.seekable = False
        chunk.read(4)
        try:
            chunk.skip()
        except EOFError:
            pass
        else:
            raise AssertionError('skip() on a truncated non-seekable chunk must raise EOFError')
    finally:
        r.close()

# === Segment 18 ===
import io
import struct
import wave

def test_initfp_breaks_on_eof_after_data_chunk_s18_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    data = b'\x01\x02\x03\x04'
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    trailing = b'\x00\x00'
    body = b'WAVE' + fmt_chunk + data_chunk + trailing
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    r = wave.Wave_read(io.BytesIO(riff))
    try:
        assert r.getnchannels() == nchannels
        assert r.getsampwidth() == sampwidth
        assert r.getframerate() == framerate
        assert r.getnframes() == len(data) // (nchannels * sampwidth)
        assert r.readframes(r.getnframes()) == data
    finally:
        r.close()

# === Segment 19 ===
import io
import struct
import wave

def test_initfp_break_after_data_chunk_ignores_trailing_chunks_s19_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    body = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    try:
        r = wave.Wave_read(io.BytesIO(riff))
    except wave.Error:
        return
    else:
        r.close()
        raise AssertionError('Wave_read must raise Error when the data chunk is missing')

# === Segment 20 ===
import io
import struct
import wave

def test_missing_data_chunk_raises_error_s20_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    body = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    try:
        r = wave.Wave_read(io.BytesIO(riff))
    except wave.Error:
        return
    else:
        r.close()
        raise AssertionError('Wave_read must raise Error when the data chunk is missing')

# === Segment 21 ===
import io
import struct
import wave

def test_missing_data_chunk_error_message_s21_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    body = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    try:
        r = wave.Wave_read(io.BytesIO(riff))
    except wave.Error as e:
        assert str(e) == 'fmt chunk and/or data chunk missing', 'unexpected error message: %r' % (str(e),)
    else:
        r.close()
        raise AssertionError('Wave_read must raise Error when the data chunk is missing')

# === Segment 22 ===
import io
import struct
import wave

def test_missing_data_chunk_error_message_exact_s22_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    body = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    try:
        r = wave.Wave_read(io.BytesIO(riff))
    except wave.Error as e:
        assert str(e) == 'fmt chunk and/or data chunk missing', 'unexpected error message: %r' % (str(e),)
    else:
        r.close()
        raise AssertionError('Wave_read must raise Error when the data chunk is missing')

# === Segment 23 ===
import io
import struct
import wave

def test_missing_data_chunk_error_message_is_not_empty_s23_1():
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    body = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    try:
        r = wave.Wave_read(io.BytesIO(riff))
    except wave.Error as e:
        assert str(e) == 'fmt chunk and/or data chunk missing', 'unexpected error message: %r' % (str(e),)
    else:
        r.close()
        raise AssertionError('Wave_read must raise Error when the data chunk is missing')

# === Segment 24 ===
import io
import struct
import wave

def test_initfp_failure_closes_opened_file_s24_1():
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(b'NOTRIFF....')
        opened_files = []
        real_open = open

        def tracking_open(*args, **kwargs):
            f = real_open(*args, **kwargs)
            opened_files.append(f)
            return f
        import builtins
        original_open = builtins.open
        builtins.open = tracking_open
        try:
            try:
                wave.Wave_read(path)
            except wave.Error:
                pass
            else:
                raise AssertionError('Wave_read should have raised Error for a non-RIFF file')
        finally:
            builtins.open = original_open
        assert opened_files, 'Wave_read did not open the file via builtins.open'
        assert opened_files[0].closed, 'Wave_read.__init__ must close the file it opened when initfp() raises'
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 25 ===
import io
import wave

def test_initfp_failure_closes_opened_file_via_flush_side_effect_s25_1():
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(b'NOTRIFF....')
        events = []
        real_open = open

        class TrackingFile:

            def __init__(self, f):
                self._f = f

            def close(self):
                events.append('close')
                return self._f.close()

            def flush(self):
                events.append('flush')
                return self._f.flush()

            def __getattr__(self, name):
                return getattr(self._f, name)

        def tracking_open(*args, **kwargs):
            return TrackingFile(real_open(*args, **kwargs))
        import builtins
        original_open = builtins.open
        builtins.open = tracking_open
        try:
            try:
                wave.Wave_read(path)
            except wave.Error:
                pass
            else:
                raise AssertionError('Wave_read should have raised Error for a non-RIFF file')
        finally:
            builtins.open = original_open
        assert 'close' in events, 'Wave_read.__init__ must close the file it opened when initfp() raises; observed events: %r' % (events,)
        assert 'flush' not in events, 'Wave_read.__init__ must not merely flush the file it opened when initfp() raises; observed events: %r' % (events,)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 26 ===
def test_initfp_failure_closes_opened_file_handle_s26_1():
    import os
    import tempfile
    import builtins
    import wave
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(b'NOTRIFF....')
        opened_files = []
        real_open = builtins.open

        def tracking_open(*args, **kwargs):
            f = real_open(*args, **kwargs)
            opened_files.append(f)
            return f
        original_open = builtins.open
        builtins.open = tracking_open
        try:
            try:
                wave.Wave_read(path)
            except wave.Error:
                pass
            else:
                raise AssertionError('Wave_read should have raised Error for a non-RIFF file')
        finally:
            builtins.open = original_open
        assert opened_files, 'Wave_read did not open the file via builtins.open'
        assert opened_files[0].closed, 'Wave_read.__init__ must close the file it opened when initfp() raises'
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 27 ===
def test_data_seek_needed_controls_seek_before_read_s27_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 8
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    data_chunk = frames
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data_chunk))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(data_chunk)))
    buf.write(data_chunk)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        first = w.readframes(4)
        assert first == frames[:4]
        w.rewind()
        second = w.readframes(4)
        assert second == frames[:4], 'readframes after rewind must return the first frames; got %r' % (second,)
    finally:
        w.close()

# === Segment 28 ===
def test_data_seek_needed_truthy_seeks_before_read_s28_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 8
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    data_chunk = frames
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data_chunk))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(data_chunk)))
    buf.write(data_chunk)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(nframes) == frames
        w.rewind()
        assert w._data_seek_needed == 1
        got = w.readframes(1)
        assert got == frames[:1], 'readframes after rewind must seek back to data start; got %r' % (got,)
    finally:
        w.close()

# === Segment 29 ===
def test_data_seek_needed_int_one_triggers_seek_s29_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 8
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(4) == frames[:4]
        w.setpos(0)
        assert w._data_seek_needed == 1
        assert w._data_seek_needed is not True
        got = w.readframes(4)
        assert got == frames[:4], 'readframes must seek when _data_seek_needed == 1 (int); got %r' % (got,)
    finally:
        w.close()

# === Segment 30 ===
def test_setpos_seek_after_partial_read_s30_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 8
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        w.setpos(5)
        got = w.readframes(2)
        assert got == frames[5:7], 'setpos(5) must position the read cursor at frame 5; got %r' % (got,)
    finally:
        w.close()

# === Segment 31 ===
def test_setpos_seek_uses_requested_position_s31_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 8
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        w.setpos(5)
        got = w.readframes(2)
        assert got == frames[5:7], 'setpos(5) must position the read cursor at frame 5; got %r' % (got,)
    finally:
        w.close()

# === Segment 32 ===
def test_chunk_read_at_exact_chunksize_returns_empty_s32_1():
    import io
    import wave
    import struct
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 4
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(nframes) == frames
        pass
    finally:
        w.close()
    buf2 = io.BytesIO()
    buf2.write(b'RIFF')
    buf2.write(struct.pack('<L', riff_size))
    buf2.write(b'WAVE')
    buf2.write(b'fmt ')
    buf2.write(struct.pack('<L', len(fmt_chunk)))
    buf2.write(fmt_chunk)
    buf2.write(b'data')
    buf2.write(struct.pack('<L', len(frames)))
    buf2.write(frames)
    buf2.write(b'EXTRA')
    buf2.seek(0)
    w2 = wave.Wave_read(buf2)
    try:
        assert w2.readframes(nframes) == frames
        result = w2.readframes(1)
        assert result == b'', "reading past the end of the data chunk must return b''; got %r" % (result,)
    finally:
        w2.close()

# === Segment 33 ===
def test_read_exact_remaining_bytes_boundary_s33_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        got = w.readframes(4)
        assert got == frames[2:6], 'got %r' % (got,)
        assert w.readframes(1) == b''
    finally:
        w.close()

# === Segment 34 ===
def test_read_size_greater_than_remaining_clamps_s34_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.write(b'EXTRA')
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        got = w.readframes(10)
        assert got == frames[2:6], 'reading more than remaining must clamp to chunk end; got %r' % (got,)
    finally:
        w.close()

# === Segment 35 ===
def test_read_size_less_than_remaining_not_clamped_s35_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.write(b'EXTRA')
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        got = w.readframes(6)
        assert got == frames[2:6], 'reading more than remaining must clamp to chunk end; got %r' % (got,)
    finally:
        w.close()

# === Segment 36 ===
def test_read_size_negative_uses_remaining_s36_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.write(b'EXTRA')
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        got = w.readframes(-1)
        assert got == frames[2:6], 'negative size must read exactly the remaining chunk bytes; got %r' % (got,)
    finally:
        w.close()

# === Segment 37 ===
def test_read_size_negative_uses_remaining_not_product_s37_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.write(b'EXTRA')
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        pass
    finally:
        w.close()
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        got = w.readframes(-1)
        assert got == frames, 'negative size must read all remaining chunk bytes; got %r' % (got,)
    finally:
        w.close()

# === Segment 38 ===
def test_wave_read_closes_file_on_initfp_failure_s38_1():
    import builtins
    import io
    import wave

    class FailingFile(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False

        def close(self):
            self.close_called = True
            super().close()
    fake = FailingFile(b'NOT A WAVE FILE AT ALL')
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        return fake
    builtins.open = fake_open
    try:
        try:
            wave.Wave_read('dummy.wav')
        except wave.Error:
            pass
        else:
            raise AssertionError('expected wave.Error for invalid WAVE data')
    finally:
        builtins.open = real_open
    assert fake.close_called, 'Wave_read must close the file it opened when initfp fails'

# === Segment 39 ===
def test_readframes_after_seek_uses_data_seek_needed_s39_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 6
    frames = bytes(range(nframes))
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        assert w.readframes(2) == frames[:2]
        w.rewind()
        got = w.readframes(2)
        assert got == frames[:2], 'after rewind, readframes must return the first frames again; got %r' % (got,)
        got2 = w.readframes(-1)
        assert got2 == frames[2:], 'continuing read must return remaining frames; got %r' % (got2,)
    finally:
        w.close()

# === Segment 40 ===
def test_readframes_applies_convert_function_s40_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 4
    frames = b'\x01\x02\x03\x04'
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        w._convert = lambda data: data[::-1]
        got = w.readframes(nframes)
        assert got == frames[::-1], 'readframes must apply self._convert to the data; got %r, expected %r' % (got, frames[::-1])
    finally:
        w.close()

# === Segment 41 ===
def test_readframes_convert_does_not_seek_data_chunk_s41_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 1
    framerate = 8000
    nframes = 4
    frames = b'\x01\x02\x03\x04'
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        seen = {}

        def convert(data):
            seen['tell'] = w._data_chunk.tell()
            return data
        w._convert = convert
        got = w.readframes(nframes)
        assert got == frames, 'readframes must return the raw frames; got %r' % (got,)
        assert seen.get('tell') == 0, 'readframes must not seek the data chunk before converting; data chunk tell was %r' % (seen.get('tell'),)
    finally:
        w.close()

# === Segment 42 ===
def test_read_fmt_chunk_truncated_raises_eoferror_s42_1():
    import io
    import struct
    import wave
    fmt_chunk = b'\x01\x00'
    riff_size = 4 + (8 + len(fmt_chunk))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.seek(0)
    try:
        wave.Wave_read(buf)
    except EOFError:
        pass
    else:
        raise AssertionError('truncated fmt chunk must raise EOFError')

# === Segment 43 ===
def test_read_fmt_chunk_truncated_raises_eoferror_s43_1():
    import io
    import struct
    import wave

    def make_wave(fmt_chunk):
        riff_size = 4 + (8 + len(fmt_chunk))
        buf = io.BytesIO()
        buf.write(b'RIFF')
        buf.write(struct.pack('<L', riff_size))
        buf.write(b'WAVE')
        buf.write(b'fmt ')
        buf.write(struct.pack('<L', len(fmt_chunk)))
        buf.write(fmt_chunk)
        buf.seek(0)
        return buf
    fmt_chunk_pcm = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1)
    try:
        wave.Wave_read(make_wave(fmt_chunk_pcm))
    except EOFError:
        pass
    else:
        raise AssertionError('truncated PCM fmt chunk (missing sampwidth) must raise EOFError')
    fmt_chunk_ext = struct.pack('<HHLLH', 65534, 1, 8000, 8000, 1)
    try:
        wave.Wave_read(make_wave(fmt_chunk_ext))
    except EOFError:
        pass
    else:
        raise AssertionError('truncated EXTENSIBLE fmt chunk must raise EOFError')
    fmt_chunk_ext2 = struct.pack('<HHLLH', 65534, 1, 8000, 8000, 1)
    fmt_chunk_ext2 += struct.pack('<H', 22)
    fmt_chunk_ext2 += struct.pack('<HL16s', 16, 0, wave.KSDATAFORMAT_SUBTYPE_PCM)
    try:
        wave.Wave_read(make_wave(fmt_chunk_ext2))
    except EOFError:
        pass
    else:
        raise AssertionError('truncated EXTENSIBLE fmt chunk (missing sampwidth) must raise EOFError')

# === Segment 44 ===
def test_setpos_then_readframes_returns_correct_data_s44_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    samples = [100, 200, 300, 400]
    frames = struct.pack('<4h', *samples)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    data_chunk = frames
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data_chunk))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(data_chunk)))
    buf.write(data_chunk)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        first = w.readframes(2)
        assert first == struct.pack('<2h', 100, 200), 'initial readframes(2) must return samples 100 and 200; got %r' % (first,)
        w.setpos(2)
        rest = w.readframes(2)
        assert rest == struct.pack('<2h', 300, 400), 'after setpos(2), readframes(2) must return samples 300 and 400; got %r' % (rest,)
    finally:
        w.close()

# === Segment 45 ===
def test_close_with_file_object_does_not_raise_s45_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    frames = struct.pack('<2h', 100, 200)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    w.close()
    assert w._file is None

# === Segment 46 ===
def test_close_after_reading_from_path_closes_file_s46_1():
    import io
    import os
    import struct
    import tempfile
    import wave
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    frames = struct.pack('<2h', 100, 200)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    fd, path = tempfile.mkstemp(suffix='.wav')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(buf.getvalue())
        w = wave.Wave_read(path)
        opened_file = w._i_opened_the_file
        assert opened_file is not None
        w.close()
        assert opened_file.closed, 'close() must close the file opened from a path'
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 47 ===
def test_close_after_reading_from_path_closes_file_and_does_not_raise_s47_1():
    import io
    import os
    import struct
    import tempfile
    import wave
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    frames = struct.pack('<2h', 100, 200)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    fd, path = tempfile.mkstemp(suffix='.wav')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(buf.getvalue())
        w = wave.Wave_read(path)
        assert w.readframes(2) == frames
        w.close()
        assert w._file is None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 48 ===
def test_init_failure_reraises_original_error_not_data_chunk_error_s48_1():
    import os
    import tempfile
    import wave
    fd, path = tempfile.mkstemp(suffix='.wav')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(b'NOTARIFF' + b'\x00' * 32)
        try:
            wave.Wave_read(path)
        except wave.Error as e:
            assert 'RIFF' in str(e), 'expected the original RIFF error to be re-raised, got: %r' % (str(e),)
        else:
            raise AssertionError('expected wave.Error to be raised')
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 49 ===
def test_init_failure_reraises_original_error_not_data_chunk_error_s49_1():
    import os
    import tempfile
    import wave
    fd, path = tempfile.mkstemp(suffix='.wav')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(b'NOTARIFF' + b'\x00' * 32)
        try:
            wave.Wave_read(path)
        except wave.Error as e:
            assert 'RIFF' in str(e), 'expected the original RIFF error to be re-raised, got: %r' % (str(e),)
        else:
            raise AssertionError('expected wave.Error to be raised')
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 50 ===
def test_setpos_out_of_range_raises_error_s50_1():
    import io
    import struct
    import wave
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    frames = struct.pack('<2h', 100, 200)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(frames))
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<L', riff_size))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<L', len(fmt_chunk)))
    buf.write(fmt_chunk)
    buf.write(b'data')
    buf.write(struct.pack('<L', len(frames)))
    buf.write(frames)
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        try:
            w.setpos(3)
        except wave.Error:
            pass
        else:
            raise AssertionError('setpos with out-of-range position should raise wave.Error')
    finally:
        w.close()
