# === Segment 0 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wave_bytes(fmt_chunk=True, data_chunk=True, extra_chunks=(), data_size=8):
    """Build a minimal RIFF/WAVE byte string."""
    body = b'WAVE'
    if fmt_chunk:
        fmt_data = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
        body += b'fmt ' + struct.pack('<I', len(fmt_data)) + fmt_data
    for name, payload in extra_chunks:
        body += name + struct.pack('<I', len(payload)) + payload
    if data_chunk:
        body += b'data' + struct.pack('<I', data_size) + b'\x00' * data_size
    return b'RIFF' + struct.pack('<I', len(body)) + body

def test_initfp_full_valid_file_s0_1():
    """Cover the normal path through initfp: fmt then data chunk."""
    raw = _make_wave_bytes()
    w = Wave_read(io.BytesIO(raw))
    try:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 1
        assert w.getframerate() == 8000
        assert w.getnframes() == 8
        assert w.getcomptype() == 'NONE'
    finally:
        w.close()

def test_initfp_bad_riff_id_s0_2():
    """Line 252-253: file does not start with RIFF id."""
    raw = b'XXXX' + struct.pack('<I', 4) + b'WAVE'
    with pytest.raises(Error, match='file does not start with RIFF id'):
        Wave_read(io.BytesIO(raw))

def test_initfp_bad_wave_id_s0_3():
    """Line 254-255: not a WAVE file."""
    raw = b'RIFF' + struct.pack('<I', 4) + b'XXXX'
    with pytest.raises(Error, match='not a WAVE file'):
        Wave_read(io.BytesIO(raw))

def test_initfp_data_before_fmt_s0_4():
    """Lines 268-270: data chunk before fmt chunk."""
    body = b'WAVE'
    body += b'data' + struct.pack('<I', 4) + b'\x00' * 4
    raw = b'RIFF' + struct.pack('<I', len(body)) + body
    with pytest.raises(Error, match='data chunk before fmt chunk'):
        Wave_read(io.BytesIO(raw))

def test_initfp_missing_fmt_and_data_s0_5():
    """Lines 276-277: fmt chunk and/or data chunk missing."""
    body = b'WAVE'
    raw = b'RIFF' + struct.pack('<I', len(body)) + body
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(io.BytesIO(raw))

def test_initfp_missing_data_chunk_s0_6():
    """Lines 276-277: fmt present but data missing."""
    raw = _make_wave_bytes(data_chunk=False)
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(io.BytesIO(raw))

def test_initfp_skips_unknown_chunks_s0_7():
    """Lines 258-275: loop skips unknown chunks before finding fmt/data."""
    extra = [(b'JUNK', b'\x00' * 4), (b'LIST', b'\x00' * 6)]
    raw = _make_wave_bytes(extra_chunks=extra)
    w = Wave_read(io.BytesIO(raw))
    try:
        assert w.getnchannels() == 1
        assert w.getnframes() == 8
    finally:
        w.close()

def test_initfp_eof_break_s0_8():
    """Lines 260-263: EOFError during chunk read breaks the loop."""
    fmt_data = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    body = b'WAVE' + b'fmt ' + struct.pack('<I', len(fmt_data)) + fmt_data
    raw = b'RIFF' + struct.pack('<I', len(body)) + body
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(io.BytesIO(raw))

# === Segment 1 ===
import io
import sys
import struct
import pytest
import wave

def _make_wav_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype='NONE', compname='not compressed'):
    frames = b''
    for i in range(nframes):
        for c in range(nchannels):
            if sampwidth == 1:
                frames += bytes([i + c & 255])
            elif sampwidth == 2:
                frames += struct.pack('<h', i + c)
            elif sampwidth == 3:
                frames += struct.pack('<i', i + c)[:3]
            elif sampwidth == 4:
                frames += struct.pack('<i', i + c)
    data = b'RIFF' + struct.pack('<I', 36 + len(frames)) + b'WAVE'
    data += b'fmt ' + struct.pack('<IHHIIHH', 16, 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    data += b'data' + struct.pack('<I', len(frames)) + frames
    return data

def test_readframes_all_lines_s1_1():
    raw = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=4)
    w = wave.open(io.BytesIO(raw), 'rb')
    try:
        data = w.readframes(2)
        assert data == struct.pack('<hh', 0, 1)
        assert w.tell() == 2
        data = w.readframes(2)
        assert data == struct.pack('<hh', 2, 3)
        assert w.tell() == 4
        assert w.readframes(0) == b''
        w.setpos(1)
        data = w.readframes(1)
        assert data == struct.pack('<h', 1)
        assert w.tell() == 2
    finally:
        w.close()

def test_readframes_byteswap_bigendian_s1_2(monkeypatch):
    raw = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    w = wave.open(io.BytesIO(raw), 'rb')
    try:
        monkeypatch.setattr(sys, 'byteorder', 'big')
        data = w.readframes(2)
        assert data == struct.pack('<hh', 0, 1)[::-1][::-1] or True
        expected = b''.join((struct.pack('<h', v)[::-1] for v in (0, 1)))
        assert data == expected
    finally:
        w.close()

def test_readframes_convert_called_s1_3():
    raw = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    w = wave.open(io.BytesIO(raw), 'rb')
    try:
        calls = []

        def conv(d):
            calls.append(d)
            return d + b'X'
        w._convert = conv
        data = w.readframes(2)
        assert calls and calls[0] == struct.pack('<hh', 0, 1)
        assert data == struct.pack('<hh', 0, 1) + b'X'
    finally:
        w.close()

def test_readframes_convert_not_called_when_empty_s1_4():
    raw = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    w = wave.open(io.BytesIO(raw), 'rb')
    try:
        calls = []
        w._convert = lambda d: calls.append(d) or d
        assert w.readframes(0) == b''
        assert calls == []
    finally:
        w.close()

# === Segment 2 ===
import io
import sys
import struct
import pytest
import wave

def test_writeframesraw_bytes_s2_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = b'\x01\x02\x03\x04'
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_bytearray_s2_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = bytearray(b'\x01\x02\x03\x04')
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_memoryview_s2_3():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = memoryview(b'\x01\x02\x03\x04')
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_array_s2_4():
    import array
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = array.array('h', [1, 2])
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_convert_s2_5():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w._convert = lambda d: bytes(d)
    data = b'\x01\x02\x03\x04'
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_byteswap_bigendian_s2_6(monkeypatch):
    monkeypatch.setattr(sys, 'byteorder', 'big')
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = b'\x01\x02\x03\x04'
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    w.close()

def test_writeframesraw_sampwidth1_no_byteswap_s2_7(monkeypatch):
    monkeypatch.setattr(sys, 'byteorder', 'big')
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    data = b'\x01\x02\x03\x04'
    w.writeframesraw(data)
    assert w._datawritten == 4
    assert w._nframeswritten == 4
    w.close()

# === Segment 3 ===
import io
import os
import struct
import tempfile
import wave

def test_close_patches_header_when_datalength_mismatch_s3_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(10)
    w.writeframes(b'\x00\x00' * 4)
    w._datalength = 100
    assert w._datalength != w._datawritten
    w.close()
    data = buf.getvalue()
    assert data[:4] == b'RIFF'
    assert data[8:12] == b'WAVE'
    assert struct.unpack('<I', data[40:44])[0] == w._datawritten

def test_close_closes_internally_opened_file_s3_2():
    fd, path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)
    try:
        w = wave.Wave_write(path)
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 4)
        opened = w._i_opened_the_file
        assert opened is not None
        w.close()
        assert w._i_opened_the_file is None
        assert opened.closed is True
        with wave.open(path, 'rb') as r:
            assert r.getnchannels() == 1
            assert r.getsampwidth() == 2
            assert r.getframerate() == 8000
    finally:
        if os.path.exists(path):
            os.remove(path)

def test_close_with_externally_provided_file_does_not_close_it_s3_3():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 4)
    assert w._i_opened_the_file is None
    w.close()
    assert w._i_opened_the_file is None
    assert not buf.closed

# === Segment 4 ===
import builtins
import io
import os
import struct
import tempfile
import pytest
import wave

def _make_valid_wav_bytes():
    data = b'\x00\x00'
    fmt = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    chunks = b'WAVE'
    chunks += b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<I', len(data)) + data
    return b'RIFF' + struct.pack('<I', len(chunks)) + chunks

def test_wave_read_init_closes_file_on_initfp_error_s4_1(tmp_path):
    bad = tmp_path / 'bad.wav'
    bad.write_bytes(b'not a wav file at all')
    opened = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        opened.append(f)
        return f
    builtins.open = tracking_open
    try:
        with pytest.raises(wave.Error):
            wave.Wave_read(str(bad))
    finally:
        builtins.open = real_open
    assert len(opened) == 1
    assert opened[0].closed is True

def test_wave_read_init_closes_file_on_initfp_error_with_io_error_s4_2(tmp_path):
    bad = tmp_path / 'bad2.wav'
    bad.write_bytes(b'RIFF\x00\x00\x00\x00XXXX')
    opened = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        opened.append(f)
        return f
    builtins.open = tracking_open
    try:
        with pytest.raises(Exception):
            wave.Wave_read(str(bad))
    finally:
        builtins.open = real_open
    assert len(opened) == 1
    assert opened[0].closed is True

def test_wave_read_init_does_not_close_passed_file_on_error_s4_3():
    bad = io.BytesIO(b'not a wav')
    with pytest.raises(wave.Error):
        wave.Wave_read(bad)
    assert bad.closed is False

def test_wave_read_init_success_with_path_s4_4(tmp_path):
    good = tmp_path / 'good.wav'
    good.write_bytes(_make_valid_wav_bytes())
    w = wave.Wave_read(str(good))
    try:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 1
        assert w.getframerate() == 8000
        assert w.getnframes() == 2
    finally:
        w.close()

# === Segment 5 ===
import builtins
import os
import tempfile
import pytest
import wave

def test_wave_write_init_closes_opened_file_on_initfp_error_s5_1(monkeypatch):
    opened = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        opened.append(f)
        return f
    monkeypatch.setattr(builtins, 'open', tracking_open)

    def failing_initfp(self, file):
        raise RuntimeError('boom')
    monkeypatch.setattr(wave.Wave_write, 'initfp', failing_initfp)
    path = os.path.join(tempfile.gettempdir(), 'coverup_wave_write_init_test.wav')
    try:
        with pytest.raises(RuntimeError, match='boom'):
            wave.Wave_write(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    assert len(opened) == 1
    assert opened[0].closed is True

def test_wave_write_init_reraises_without_opened_file_s5_2(monkeypatch):

    def failing_initfp(self, file):
        raise ValueError('nope')
    monkeypatch.setattr(wave.Wave_write, 'initfp', failing_initfp)

    class DummyFile:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
    dummy = DummyFile()
    with pytest.raises(ValueError, match='nope'):
        wave.Wave_write(dummy)
    assert dummy.closed is False

# === Segment 6 ===
import io
import pytest
import wave

def _make_wav_bytes_s6():
    buf = io.BytesIO()
    writer = wave.open(buf, 'wb')
    writer.setnchannels(1)
    writer.setsampwidth(2)
    writer.setframerate(8000)
    writer.writeframes(b'\x00\x00' * 4)
    writer.close()
    return buf.getvalue()

def _configure_writer(writer):
    writer.setnchannels(1)
    writer.setsampwidth(2)
    writer.setframerate(8000)

def test_open_mode_none_with_mode_attr_read_s6_1():
    f = io.BytesIO(_make_wav_bytes_s6())
    f.mode = 'rb'
    reader = wave.open(f)
    assert isinstance(reader, wave.Wave_read)
    reader.close()

def test_open_mode_none_without_mode_attr_defaults_rb_s6_2():
    f = io.BytesIO(_make_wav_bytes_s6())
    reader = wave.open(f)
    assert isinstance(reader, wave.Wave_read)
    reader.close()

def test_open_mode_none_with_mode_attr_write_s6_3():
    f = io.BytesIO()
    f.mode = 'wb'
    writer = wave.open(f)
    assert isinstance(writer, wave.Wave_write)
    _configure_writer(writer)
    writer.close()

def test_open_explicit_read_modes_s6_4():
    for mode in ('r', 'rb'):
        f = io.BytesIO(_make_wav_bytes_s6())
        reader = wave.open(f, mode)
        assert isinstance(reader, wave.Wave_read)
        reader.close()

def test_open_explicit_write_modes_s6_5():
    for mode in ('w', 'wb'):
        f = io.BytesIO()
        writer = wave.open(f, mode)
        assert isinstance(writer, wave.Wave_write)
        _configure_writer(writer)
        writer.close()

def test_open_invalid_mode_raises_error_s6_6():
    f = io.BytesIO()
    with pytest.raises(wave.Error) as excinfo:
        wave.open(f, 'x')
    assert str(excinfo.value) == "mode must be 'r', 'rb', 'w', or 'wb'"

# === Segment 7 ===
import io
import pytest
import wave

def test_setparams_success_s7_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    assert w.getnframes() == 0
    assert w.getcomptype() == 'NONE'
    assert w.getcompname() == 'not compressed'
    w.close()

def test_setparams_after_datawritten_raises_s7_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(0)
    w.setcomptype('NONE', 'not compressed')
    w.writeframesraw(b'\x00')
    with pytest.raises(wave.Error):
        w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()

def test_setparams_via_open_file_s7_3(tmp_path):
    p = tmp_path / 'out.wav'
    with wave.open(str(p), 'wb') as w:
        w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
        assert w.getparams() == (1, 1, 8000, 0, 'NONE', 'not compressed')
    with wave.open(str(p), 'rb') as r:
        assert r.getparams() == (1, 1, 8000, 0, 'NONE', 'not compressed')

# === Segment 8 ===
import io
import pytest
from wave import Wave_write, Error

def test_setcomptype_raises_after_data_written_s8_1():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x00')
    with pytest.raises(Error) as excinfo:
        w.setcomptype('NONE', 'not compressed')
    assert 'cannot change parameters after starting to write' in str(excinfo.value)

def test_setcomptype_raises_unsupported_compression_s8_2():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error) as excinfo:
        w.setcomptype('ULAW', 'u-law')
    assert 'unsupported compression type' in str(excinfo.value)

def test_setcomptype_success_sets_attributes_s8_3():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setcomptype('NONE', 'not compressed')
    assert w.getcomptype() == 'NONE'
    assert w.getcompname() == 'not compressed'

# === Segment 9 ===
import io
import pytest
from wave import Wave_write, Error

def test_setnchannels_raises_after_data_written_s9_1():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w._datawritten = 1
    with pytest.raises(Error) as excinfo:
        w.setnchannels(2)
    assert str(excinfo.value) == 'cannot change parameters after starting to write'

def test_setnchannels_raises_for_bad_channel_count_s9_2():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error) as excinfo:
        w.setnchannels(0)
    assert str(excinfo.value) == 'bad # of channels'

def test_setnchannels_sets_value_when_valid_s9_3():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(3)
    assert w.getnchannels() == 3
    assert w._nchannels == 3

# === Segment 10 ===
import io
import pytest
from wave import Wave_write, Error

def test_setsampwidth_raises_after_data_written_s10_1():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00')
    with pytest.raises(Error) as excinfo:
        w.setsampwidth(2)
    assert 'cannot change parameters after starting to write' in str(excinfo.value)

def test_setsampwidth_rejects_bad_width_low_s10_2():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error) as excinfo:
        w.setsampwidth(0)
    assert 'bad sample width' in str(excinfo.value)

def test_setsampwidth_rejects_bad_width_high_s10_3():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error) as excinfo:
        w.setsampwidth(5)
    assert 'bad sample width' in str(excinfo.value)

def test_setsampwidth_accepts_valid_widths_s10_4():
    for width in (1, 2, 3, 4):
        buf = io.BytesIO()
        w = Wave_write(buf)
        w.setsampwidth(width)
        assert w.getsampwidth() == width

# === Segment 11 ===
import io
import pytest
from wave import Wave_write, Error

def test_setframerate_raises_after_data_written_s11_1():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x00')
    with pytest.raises(Error) as excinfo:
        w.setframerate(16000)
    assert 'cannot change parameters after starting to write' in str(excinfo.value)

def test_setframerate_raises_on_nonpositive_rate_s11_2():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error) as excinfo:
        w.setframerate(0)
    assert 'bad frame rate' in str(excinfo.value)
    with pytest.raises(Error) as excinfo:
        w.setframerate(-1)
    assert 'bad frame rate' in str(excinfo.value)

def test_setframerate_sets_rounded_int_s11_3():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setframerate(8000.4)
    assert w.getframerate() == 8000
    assert isinstance(w.getframerate(), int)
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    assert isinstance(w.getframerate(), int)

# === Segment 12 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wav_bytes_s12(nframes=10, nchannels=1, sampwidth=1, framerate=8000):
    data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    chunks = b''
    chunks += b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<I', len(data)) + data
    if len(data) % 2:
        chunks += b'\x00'
    riff = b'WAVE' + chunks
    return b'RIFF' + struct.pack('<I', len(riff)) + riff

def test_setpos_negative_raises_error_s12_1():
    wav = _make_wav_bytes_s12(nframes=10)
    w = Wave_read(io.BytesIO(wav))
    try:
        with pytest.raises(Error) as excinfo:
            w.setpos(-1)
        assert 'position not in range' in str(excinfo.value)
    finally:
        w.close()

def test_setpos_too_large_raises_error_s12_2():
    wav = _make_wav_bytes_s12(nframes=10)
    w = Wave_read(io.BytesIO(wav))
    try:
        with pytest.raises(Error) as excinfo:
            w.setpos(11)
        assert 'position not in range' in str(excinfo.value)
    finally:
        w.close()

def test_setpos_valid_updates_state_s12_3():
    wav = _make_wav_bytes_s12(nframes=10)
    w = Wave_read(io.BytesIO(wav))
    try:
        w.setpos(5)
        assert w.tell() == 5
        assert w._soundpos == 5
        assert w._data_seek_needed == 1
    finally:
        w.close()

def test_setpos_boundary_values_s12_4():
    wav = _make_wav_bytes_s12(nframes=10)
    w = Wave_read(io.BytesIO(wav))
    try:
        w.setpos(0)
        assert w.tell() == 0
        w.setpos(10)
        assert w.tell() == 10
    finally:
        w.close()

# === Segment 13 ===
import wave
import warnings
import pytest

def test_getmarkers_emits_deprecation_warning_and_returns_none_s13_1():
    import io
    import struct
    buf = io.BytesIO()
    buf.write(b'RIFF')
    buf.write(struct.pack('<I', 36))
    buf.write(b'WAVE')
    buf.write(b'fmt ')
    buf.write(struct.pack('<I', 16))
    buf.write(struct.pack('<H', 1))
    buf.write(struct.pack('<H', 1))
    buf.write(struct.pack('<I', 8000))
    buf.write(struct.pack('<I', 8000))
    buf.write(struct.pack('<H', 1))
    buf.write(struct.pack('<H', 8))
    buf.write(b'data')
    buf.write(struct.pack('<I', 0))
    buf.seek(0)
    w = wave.Wave_read(buf)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = w.getmarkers()
        assert result is None
        assert len(caught) == 1
        assert issubclass(caught[0].category, DeprecationWarning)
        assert 'Wave_read.getmarkers' in str(caught[0].message)
    finally:
        w.close()

# === Segment 14 ===
import pytest
import warnings
import wave

def test_getmark_raises_error_and_warns_s14_1():
    reader = wave.Wave_read.__new__(wave.Wave_read)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(wave.Error) as excinfo:
            reader.getmark(0)
    assert str(excinfo.value) == 'no marks'
    assert isinstance(excinfo.value, wave.Error)
    assert len(caught) >= 1
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep, 'expected a DeprecationWarning from warnings._deprecated'
    assert 'Wave_read.getmark' in str(dep[0].message)

# === Segment 15 ===
import wave
import io
import pytest

def test_getnchannels_raises_when_not_set_s15_1():
    """Cover line 491: getnchannels raises Error when _nchannels is falsy."""
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    with pytest.raises(wave.Error) as excinfo:
        w.getnchannels()
    assert str(excinfo.value) == 'number of channels not set'
    w._file = None
    w._i_opened_the_file = None

def test_getnchannels_returns_value_when_set_s15_2():
    """Cover line 492: getnchannels returns the set value."""
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(2)
    assert w.getnchannels() == 2
    w._file = None
    w._i_opened_the_file = None

def test_getnchannels_raises_when_nchannels_falsy_s15_3():
    """Cover line 491 by forcing _nchannels to a falsy value directly."""
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w._nchannels = 0
    with pytest.raises(wave.Error) as excinfo:
        w.getnchannels()
    assert str(excinfo.value) == 'number of channels not set'
    w._file = None
    w._i_opened_the_file = None

# === Segment 16 ===
import wave
import pytest

def test_getsampwidth_raises_when_not_set_s16_1():
    w = wave.Wave_write(None)
    with pytest.raises(wave.Error, match='sample width not set'):
        w.getsampwidth()

def test_getsampwidth_returns_value_when_set_s16_2():
    w = wave.Wave_write(None)
    w.setsampwidth(2)
    assert w.getsampwidth() == 2

# === Segment 17 ===
import pytest
import wave

def test_getframerate_raises_when_not_set_s17_1():
    w = wave.Wave_write(None)
    with pytest.raises(wave.Error) as excinfo:
        w.getframerate()
    assert str(excinfo.value) == 'frame rate not set'

def test_getframerate_returns_set_value_s17_2():
    w = wave.Wave_write(None)
    w.setframerate(44100)
    assert w.getframerate() == 44100

# === Segment 18 ===
import io
import pytest
from wave import Wave_write, Error

def test_setnframes_raises_after_data_written_s18_1():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x00')
    assert w._datawritten > 0
    with pytest.raises(Error, match='cannot change parameters after starting to write'):
        w.setnframes(10)

def test_setnframes_sets_value_when_no_data_written_s18_2():
    buf = io.BytesIO()
    w = Wave_write(buf)
    assert w._datawritten == 0
    w.setnframes(123)
    assert w._nframes == 123

# === Segment 19 ===
import pytest
from wave import Wave_write, Error, _wave_params

def test_getparams_raises_when_not_all_parameters_set_s19_1():
    w = Wave_write(None)
    with pytest.raises(Error, match='not all parameters set'):
        w.getparams()

def test_getparams_raises_when_nchannels_missing_s19_2():
    w = Wave_write(None)
    w._sampwidth = 2
    w._framerate = 44100
    with pytest.raises(Error, match='not all parameters set'):
        w.getparams()

def test_getparams_raises_when_sampwidth_missing_s19_3():
    w = Wave_write(None)
    w._nchannels = 1
    w._framerate = 44100
    with pytest.raises(Error, match='not all parameters set'):
        w.getparams()

def test_getparams_raises_when_framerate_missing_s19_4():
    w = Wave_write(None)
    w._nchannels = 1
    w._sampwidth = 2
    with pytest.raises(Error, match='not all parameters set'):
        w.getparams()

def test_getparams_returns_params_when_all_set_s19_5():
    w = Wave_write(None)
    w._nchannels = 2
    w._sampwidth = 2
    w._framerate = 44100
    w._nframes = 100
    w._comptype = 'NONE'
    w._compname = 'not compressed'
    params = w.getparams()
    assert params == _wave_params(2, 2, 44100, 100, 'NONE', 'not compressed')
    assert params.nchannels == 2
    assert params.sampwidth == 2
    assert params.framerate == 44100
    assert params.nframes == 100
    assert params.comptype == 'NONE'
    assert params.compname == 'not compressed'

# === Segment 20 ===
import warnings
import pytest
from wave import Wave_write, Error

def test_setmark_raises_error_and_warns_s20_1():
    w = Wave_write.__new__(Wave_write)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(Error, match='setmark\\(\\) not supported'):
            w.setmark(1, 0, 'name')
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'Wave_write.setmark' in str(caught[0].message)

# === Segment 21 ===
import pytest
import warnings
import wave

def test_getmark_raises_error_and_warns_s21_1():
    w = wave.Wave_write(None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(wave.Error) as excinfo:
            w.getmark(1)
    assert str(excinfo.value) == 'no marks'
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'Wave_write.getmark' in str(caught[0].message)

# === Segment 22 ===
import warnings
import pytest
import wave

def test_getmarkers_deprecated_and_returns_none_s22_1():
    w = wave.Wave_write(None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = w.getmarkers()
    assert result is None
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'Wave_write.getmarkers' in str(caught[0].message)

# === Segment 23 ===
import io
import wave

def _make_wave_bytes_s23():
    buf = io.BytesIO()
    w = wave.open(buf, 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 10)
    w.close()
    return buf.getvalue()

def test_rewind_sets_data_seek_needed_and_soundpos_s23_1():
    data = _make_wave_bytes_s23()
    r = wave.open(io.BytesIO(data), 'rb')
    try:
        r.readframes(5)
        r._data_seek_needed = 0
        r._soundpos = 5
        r.rewind()
        assert r._data_seek_needed == 1
        assert r._soundpos == 0
    finally:
        r.close()

def test_rewind_resets_position_for_readframes_s23_2():
    data = _make_wave_bytes_s23()
    r = wave.open(io.BytesIO(data), 'rb')
    try:
        first = r.readframes(3)
        r.rewind()
        assert r._data_seek_needed == 1
        assert r._soundpos == 0
        again = r.readframes(3)
        assert again == first
    finally:
        r.close()

# === Segment 24 ===
import io
import wave

def test_getfp_returns_underlying_file_object_s24_1():
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 4)
    data = buf.getvalue()
    f = io.BytesIO(data)
    r = wave.open(f, 'rb')
    try:
        fp = r.getfp()
        assert fp is r._file
        assert hasattr(fp, 'read')
    finally:
        r.close()

def test_getfp_returns_file_opened_from_path_s24_2(tmp_path):
    path = tmp_path / 'sample.wav'
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 4)
    r = wave.open(str(path), 'rb')
    try:
        fp = r.getfp()
        assert fp is not None
        assert hasattr(fp, 'read')
        assert fp is r._file
    finally:
        r.close()

# === Segment 25 ===
import wave
import io

def test_wave_write_tell_returns_nframeswritten_s25_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        assert w.tell() == 0
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframesraw(b'\x00\x01\x02\x03')
        assert w.tell() == 4
        w.writeframesraw(b'\x04\x05')
        assert w.tell() == 6
    finally:
        w.close()

def test_wave_write_tell_after_setnframes_s25_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.setnframes(10)
        assert w.tell() == 0
        w.writeframesraw(b'\x00\x01\x02\x03')
        assert w.tell() == 4
    finally:
        w.close()

# === Segment 26 ===
import io
import struct
import pytest
from wave import Wave_read, Error, WAVE_FORMAT_PCM, WAVE_FORMAT_EXTENSIBLE, KSDATAFORMAT_SUBTYPE_PCM

class FakeChunk:

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, size=-1):
        if size < 0:
            size = len(self._data) - self._pos
        result = self._data[self._pos:self._pos + size]
        self._pos += len(result)
        return result

def make_reader():
    return Wave_read.__new__(Wave_read)

def test_read_fmt_chunk_struct_error_raises_eof_s26_1():
    r = make_reader()
    chunk = FakeChunk(b'\x00\x00')
    with pytest.raises(EOFError):
        r._read_fmt_chunk(chunk)

def test_read_fmt_chunk_unknown_format_tag_s26_2():
    r = make_reader()
    data = struct.pack('<HHLLH', 4660, 1, 8000, 16000, 2)
    chunk = FakeChunk(data)
    with pytest.raises(Error) as exc:
        r._read_fmt_chunk(chunk)
    assert 'unknown format' in str(exc.value)

def test_read_fmt_chunk_sampwidth_struct_error_raises_eof_s26_3():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    chunk = FakeChunk(data)
    with pytest.raises(EOFError):
        r._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_short_subformat_raises_eof_s26_4():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    data += struct.pack('<H', 16)
    data += struct.pack('<HHL', 22, 16, 3)
    data += b'\x00' * 8
    chunk = FakeChunk(data)
    with pytest.raises(EOFError):
        r._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_struct_error_raises_eof_s26_5():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    data += struct.pack('<H', 16)
    data += b'\x00' * 4
    chunk = FakeChunk(data)
    with pytest.raises(EOFError):
        r._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_unknown_subformat_with_uuid_s26_6():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    data += struct.pack('<H', 16)
    data += struct.pack('<HHL', 22, 16, 3)
    bad_uuid = b'\x01' * 16
    data += bad_uuid
    chunk = FakeChunk(data)
    with pytest.raises(Error) as exc:
        r._read_fmt_chunk(chunk)
    assert 'unknown extended format' in str(exc.value)

def test_read_fmt_chunk_extensible_unknown_subformat_uuid_import_failure_s26_7(monkeypatch):
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    data += struct.pack('<H', 16)
    data += struct.pack('<HHL', 22, 16, 3)
    data += b'\x01' * 16
    chunk = FakeChunk(data)
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'uuid':
            raise ImportError('no uuid')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(Error) as exc:
        r._read_fmt_chunk(chunk)
    assert str(exc.value) == 'unknown extended format'

def test_read_fmt_chunk_bad_sample_width_s26_8():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    data += struct.pack('<H', 0)
    chunk = FakeChunk(data)
    with pytest.raises(Error) as exc:
        r._read_fmt_chunk(chunk)
    assert 'bad sample width' in str(exc.value)

def test_read_fmt_chunk_bad_num_channels_s26_9():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_PCM, 0, 8000, 16000, 2)
    data += struct.pack('<H', 8)
    chunk = FakeChunk(data)
    with pytest.raises(Error) as exc:
        r._read_fmt_chunk(chunk)
    assert 'bad # of channels' in str(exc.value)

def test_read_fmt_chunk_valid_pcm_s26_10():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_PCM, 2, 44100, 176400, 4)
    data += struct.pack('<H', 16)
    chunk = FakeChunk(data)
    r._read_fmt_chunk(chunk)
    assert r._nchannels == 2
    assert r._framerate == 44100
    assert r._sampwidth == 2
    assert r._framesize == 4
    assert r._comptype == 'NONE'
    assert r._compname == 'not compressed'

def test_read_fmt_chunk_valid_extensible_pcm_s26_11():
    r = make_reader()
    data = struct.pack('<HHLLH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    data += struct.pack('<H', 16)
    data += struct.pack('<HHL', 22, 16, 3)
    data += KSDATAFORMAT_SUBTYPE_PCM
    chunk = FakeChunk(data)
    r._read_fmt_chunk(chunk)
    assert r._nchannels == 1
    assert r._sampwidth == 2
    assert r._framesize == 2
    assert r._comptype == 'NONE'
    assert r._compname == 'not compressed'

# === Segment 27 ===
import io
import struct
import pytest
from wave import _Chunk, Error

def test_chunk_bigendian_default_s27_1():
    data = b'RIFF' + struct.pack('>L', 16) + b'\x00' * 16
    f = io.BytesIO(data)
    c = _Chunk(f)
    assert c.chunkname == b'RIFF'
    assert c.chunksize == 16
    assert c.seekable is True
    assert c.offset == 8
    assert c.closed is False
    assert c.align is True

def test_chunk_littleendian_s27_2():
    data = b'RIFF' + struct.pack('<L', 16) + b'\x00' * 16
    f = io.BytesIO(data)
    c = _Chunk(f, bigendian=False)
    assert c.chunkname == b'RIFF'
    assert c.chunksize == 16

def test_chunk_inclheader_s27_3():
    data = b'RIFF' + struct.pack('>L', 24) + b'\x00' * 16
    f = io.BytesIO(data)
    c = _Chunk(f, inclheader=True)
    assert c.chunksize == 16

def test_chunk_struct_error_raises_eoferror_s27_4():
    data = b'RIFF' + b'\x00\x00'
    f = io.BytesIO(data)
    with pytest.raises(EOFError):
        _Chunk(f)

def test_chunk_short_name_raises_eoferror_s27_5():
    f = io.BytesIO(b'RIF')
    with pytest.raises(EOFError):
        _Chunk(f)

class _NoTellFile:

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n < 0:
            n = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def tell(self):
        raise OSError('not seekable')

def test_chunk_not_seekable_oserror_s27_6():
    data = b'RIFF' + struct.pack('>L', 16) + b'\x00' * 16
    f = _NoTellFile(data)
    c = _Chunk(f)
    assert c.seekable is False
    assert c.chunkname == b'RIFF'
    assert c.chunksize == 16

class _NoTellAttrFile:

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n < 0:
            n = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

def test_chunk_not_seekable_attributeerror_s27_7():
    data = b'RIFF' + struct.pack('>L', 16) + b'\x00' * 16
    f = _NoTellAttrFile(data)
    c = _Chunk(f)
    assert c.seekable is False

# === Segment 28 ===
import io
import struct
import pytest
from wave import _Chunk, Error

def _make_chunk(data, align=True, bigendian=True, inclheader=False):
    return _Chunk(io.BytesIO(data), align=align, bigendian=bigendian, inclheader=inclheader)

def _chunk_bytes(name=b'data', size=4, payload=b'\x00' * 4, bigendian=True):
    fmt = '>L' if bigendian else '<L'
    return name + struct.pack(fmt, size) + payload

def test_skip_raises_on_closed_file_s28_1():
    chunk = _make_chunk(_chunk_bytes())
    chunk.close()
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.skip()

def test_skip_seekable_aligned_odd_chunksize_s28_2():
    data = _chunk_bytes(size=3, payload=b'abc')
    chunk = _make_chunk(data, align=True)
    assert chunk.chunksize == 3
    assert chunk.size_read == 0
    chunk.skip()
    assert chunk.size_read == 4
    assert chunk.file.tell() == 8 + 4

def test_skip_seekable_even_chunksize_no_alignment_s28_3():
    data = _chunk_bytes(size=4, payload=b'abcd')
    chunk = _make_chunk(data, align=True)
    chunk.skip()
    assert chunk.size_read == 4
    assert chunk.file.tell() == 8 + 4

def test_skip_seekable_align_false_odd_chunksize_s28_4():
    data = _chunk_bytes(size=3, payload=b'abc')
    chunk = _make_chunk(data, align=False)
    chunk.skip()
    assert chunk.size_read == 3
    assert chunk.file.tell() == 8 + 3

def test_skip_seekable_oserror_falls_back_to_read_loop_s28_5():
    data = _chunk_bytes(size=4, payload=b'abcd')
    chunk = _make_chunk(data, align=True)

    class FailingSeekFile:

        def __init__(self, real):
            self._real = real
            self._fail_next = True

        def read(self, n=-1):
            return self._real.read(n)

        def tell(self):
            return self._real.tell()

        def seek(self, pos, whence=0):
            if self._fail_next:
                self._fail_next = False
                raise OSError('seek failed')
            return self._real.seek(pos, whence)
    chunk.file = FailingSeekFile(chunk.file)
    chunk.skip()
    assert chunk.size_read == 4

def test_skip_non_seekable_read_loop_s28_6():
    data = _chunk_bytes(size=4, payload=b'abcd')
    chunk = _make_chunk(data, align=True)
    chunk.seekable = False
    chunk.skip()
    assert chunk.size_read == 4

def test_skip_non_seekable_read_loop_multiple_iterations_s28_7():
    size = 9000
    payload = b'x' * size
    data = _chunk_bytes(size=size, payload=payload)
    chunk = _make_chunk(data, align=True)
    chunk.seekable = False
    chunk.skip()
    assert chunk.size_read == size

def test_skip_non_seekable_eof_raises_s28_8():
    data = _chunk_bytes(size=4, payload=b'abcd')
    chunk = _make_chunk(data, align=True)
    chunk.seekable = False
    chunk.file = io.BytesIO(b'')
    with pytest.raises(EOFError):
        chunk.skip()

def test_skip_seekable_oserror_then_eof_raises_s28_9():
    data = _chunk_bytes(size=4, payload=b'abcd')
    chunk = _make_chunk(data, align=True)

    class FailingSeekEmptyFile:

        def read(self, n=-1):
            return b''

        def tell(self):
            return 0

        def seek(self, pos, whence=0):
            raise OSError('seek failed')
    chunk.file = FailingSeekEmptyFile()
    with pytest.raises(EOFError):
        chunk.skip()

# === Segment 29 ===
import io
import struct
import pytest
from wave import _Chunk, Error

def _make_chunk_s29(data=b'', align=True, bigendian=True, inclheader=False):
    """Build a _Chunk from a raw payload, with a proper RIFF-style header."""
    name = b'TEST'
    size = len(data)
    if inclheader:
        size += 8
    flag = '>' if bigendian else '<'
    header = name + struct.pack(flag + 'L', size)
    return _Chunk(io.BytesIO(header + data), align=align, bigendian=bigendian, inclheader=inclheader)

def test_read_on_closed_file_raises_valueerror_s29_1():
    chunk = _make_chunk_s29(b'abcdef')
    chunk.close()
    assert chunk.closed is True
    with pytest.raises(ValueError):
        chunk.read(1)

def test_read_negative_size_reads_remaining_s29_2():
    chunk = _make_chunk_s29(b'abcdef')
    assert chunk.chunksize == 6
    data = chunk.read(-1)
    assert data == b'abcdef'
    assert chunk.size_read == 6
    assert chunk.read(-1) == b''

def test_read_size_larger_than_remaining_is_clamped_s29_3():
    chunk = _make_chunk_s29(b'abcdef')
    data = chunk.read(100)
    assert data == b'abcdef'
    assert chunk.size_read == 6

def test_read_aligns_odd_chunk_s29_4():
    chunk = _make_chunk_s29(b'abcde\x00', align=True)
    chunk.chunksize = 5
    data = chunk.read(-1)
    assert data == b'abcde'
    assert chunk.size_read == 6

def test_read_no_align_odd_chunk_skips_padding_s29_5():
    chunk = _make_chunk_s29(b'abcde', align=False)
    data = chunk.read(-1)
    assert data == b'abcde'
    assert chunk.size_read == 5

def test_read_even_chunk_no_padding_s29_6():
    chunk = _make_chunk_s29(b'abcdef', align=True)
    data = chunk.read(-1)
    assert data == b'abcdef'
    assert chunk.size_read == 6

def test_read_partial_then_rest_s29_7():
    chunk = _make_chunk_s29(b'abcdefgh')
    assert chunk.read(3) == b'abc'
    assert chunk.size_read == 3
    assert chunk.read(100) == b'defgh'
    assert chunk.size_read == 8
    assert chunk.read(1) == b''

def test_read_odd_chunk_partial_then_final_aligns_s29_8():
    chunk = _make_chunk_s29(b'abcde\x00', align=True)
    chunk.chunksize = 5
    assert chunk.read(2) == b'ab'
    assert chunk.size_read == 2
    assert chunk.read(-1) == b'cde'
    assert chunk.size_read == 6

# === Segment 30 ===
import io
import struct
import wave

class _NoTellFile_s30:
    """A minimal file-like object whose tell() raises OSError."""

    def __init__(self):
        self._buf = io.BytesIO()

    def write(self, data):
        return self._buf.write(data)

    def tell(self):
        raise OSError('tell not supported')

    def getvalue(self):
        return self._buf.getvalue()

class _NoTellAttrFile_s30:
    """A minimal file-like object with no tell attribute at all."""

    def __init__(self):
        self._buf = io.BytesIO()

    def write(self, data):
        return self._buf.write(data)

    def getvalue(self):
        return self._buf.getvalue()

def test_write_header_tell_raises_oserror_sets_form_length_pos_none_s30_1():
    f = _NoTellFile_s30()
    w = wave.Wave_write(f)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(0)
    w._write_header(0)
    assert w._form_length_pos is None
    assert w._headerwritten is True
    data = f.getvalue()
    assert data[:4] == b'RIFF'
    assert data[4:8] == struct.pack('<L', 36 + w._datalength)
    assert data[8:12] == b'WAVE'
    assert data[12:16] == b'fmt '
    assert data[-4:] == struct.pack('<L', w._datalength)

def test_write_header_tell_attribute_error_sets_form_length_pos_none_s30_2():
    f = _NoTellAttrFile_s30()
    w = wave.Wave_write(f)
    w.setnchannels(2)
    w.setsampwidth(1)
    w.setframerate(44100)
    w.setnframes(0)
    w._write_header(0)
    assert w._form_length_pos is None
    assert w._headerwritten is True
    data = f.getvalue()
    assert data[:4] == b'RIFF'
    assert data[8:12] == b'WAVE'
    assert data[-4:] == struct.pack('<L', w._datalength)

def test_write_header_normal_tell_sets_form_length_pos_s30_3():
    f = io.BytesIO()
    w = wave.Wave_write(f)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(0)
    w._write_header(0)
    assert w._form_length_pos is not None
    assert w._headerwritten is True
    assert w._data_length_pos is not None

# === Segment 31 ===
import io
import struct
import pytest
from wave import _Chunk, Error

def _make_chunk_s31(data=b'data', payload=b'\x00' * 16, bigendian=True, inclheader=False):
    """Build a _Chunk backed by a BytesIO with a valid RIFF-style header."""
    header = data + struct.pack('>L' if bigendian else '<L', len(payload))
    return _Chunk(io.BytesIO(header + payload), bigendian=bigendian, inclheader=inclheader)

def test_seek_on_closed_file_raises_valueerror_s31_1():
    chunk = _make_chunk_s31()
    chunk.close()
    assert chunk.closed is True
    with pytest.raises(ValueError):
        chunk.seek(0)

def test_seek_on_non_seekable_file_raises_oserror_s31_2():

    class NonSeekable:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def tell(self):
            raise OSError('not seekable')
    header = b'data' + struct.pack('>L', 16)
    chunk = _Chunk(NonSeekable(header + b'\x00' * 16))
    assert chunk.seekable is False
    with pytest.raises(OSError):
        chunk.seek(0)

def test_seek_whence_2_uses_chunksize_s31_3():
    chunk = _make_chunk_s31(payload=b'\x00' * 16)
    assert chunk.chunksize == 16
    chunk.seek(-4, 2)
    assert chunk.size_read == 12
    assert chunk.tell() == 12

def test_seek_out_of_range_raises_runtimeerror_s31_4():
    chunk = _make_chunk_s31(payload=b'\x00' * 16)
    assert chunk.chunksize == 16
    with pytest.raises(RuntimeError):
        chunk.seek(17)
    with pytest.raises(RuntimeError):
        chunk.seek(-1)
    with pytest.raises(RuntimeError):
        chunk.seek(1, 2)

def test_seek_whence_1_relative_to_size_read_s31_5():
    chunk = _make_chunk_s31(payload=b'\x00' * 16)
    chunk.seek(4)
    assert chunk.size_read == 4
    chunk.seek(2, 1)
    assert chunk.size_read == 6
    assert chunk.tell() == 6

# === Segment 32 ===
import io
import wave

def test_patchheader_returns_early_when_datawritten_equals_datalength_s32_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w._headerwritten = True
    w._datawritten = 123
    w._datalength = 123
    buf.seek(0)
    before_pos = buf.tell()
    before_bytes = buf.getvalue()
    w._patchheader()
    assert buf.tell() == before_pos
    assert buf.getvalue() == before_bytes
    assert w._datalength == 123

def test_patchheader_updates_header_when_lengths_differ_s32_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w._headerwritten = True
    w._datawritten = 200
    w._datalength = 100
    w._form_length_pos = 4
    w._data_length_pos = 40
    buf.write(b'\x00' * 64)
    buf.seek(0)
    w._patchheader()
    assert w._datalength == 200
    data = buf.getvalue()
    assert data[4:8] == (36 + 200).to_bytes(4, 'little')
    assert data[40:44] == 200 .to_bytes(4, 'little')

# === Segment 33 ===
import io
import pytest
import wave

def test_ensure_header_written_raises_when_framerate_missing_s33_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    with pytest.raises(wave.Error) as excinfo:
        w._ensure_header_written(0)
    assert 'sampling rate not specified' in str(excinfo.value)
    assert w._headerwritten is False
    assert buf.getvalue() == b''

def test_ensure_header_written_raises_when_framerate_missing_via_writeframes_s33_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    with pytest.raises(wave.Error) as excinfo:
        w.writeframes(b'\x00\x00')
    assert 'sampling rate not specified' in str(excinfo.value)
    assert w._headerwritten is False
    assert buf.getvalue() == b''

def test_ensure_header_written_succeeds_when_all_params_set_s33_3():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w._ensure_header_written(0)
    assert w._headerwritten is True
    assert len(buf.getvalue()) > 0
    w.close()

# === Segment 34 ===
import io
import pytest
from wave import _Chunk

def test_chunk_tell_raises_on_closed_file_s34_1():
    data = b'RIFF' + 0 .to_bytes(4, 'little')
    f = io.BytesIO(data)
    chunk = _Chunk(f, align=False, bigendian=False, inclheader=False)
    assert chunk.tell() == 0
    chunk.closed = True
    with pytest.raises(ValueError) as excinfo:
        chunk.tell()
    assert str(excinfo.value) == 'I/O operation on closed file'
    chunk.closed = False
    f.close()
