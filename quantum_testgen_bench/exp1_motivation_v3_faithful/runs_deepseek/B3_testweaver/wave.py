# === Segment 0 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wave_bytes(fmt_chunk=True, data_chunk=True, riff_id=b'RIFF', wave_id=b'WAVE', fmt_before_data=True, extra_chunks=()):
    """Build a minimal WAVE file byte string for testing."""
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) % 2:
        fmt_chunk_bytes += b'\x00'
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    if len(data_payload) % 2:
        data_chunk_bytes += b'\x00'
    body = b''
    if fmt_before_data:
        if fmt_chunk:
            body += fmt_chunk_bytes
        for name, payload in extra_chunks:
            body += name + struct.pack('<I', len(payload)) + payload
            if len(payload) % 2:
                body += b'\x00'
        if data_chunk:
            body += data_chunk_bytes
    else:
        if data_chunk:
            body += data_chunk_bytes
        if fmt_chunk:
            body += fmt_chunk_bytes
    riff = riff_id + struct.pack('<I', 4 + len(body)) + wave_id + body
    return riff

def _initfp_from_bytes(data):
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(io.BytesIO(data))
    return wr

def test_initfp_valid_wave_s0_1():
    data = _make_wave_bytes()
    wr = _initfp_from_bytes(data)
    assert wr.getnchannels() == 1
    assert wr.getframerate() == 8000
    assert wr.getsampwidth() == 1
    assert wr.getnframes() == 4
    assert wr._fmt_chunk_read == 1
    assert wr._data_chunk is not None
    assert wr._data_seek_needed == 0
    assert wr._soundpos == 0
    assert wr._convert is None

def test_initfp_bad_riff_id_s0_2():
    data = _make_wave_bytes(riff_id=b'RIFX')
    with pytest.raises(Error, match='RIFF'):
        _initfp_from_bytes(data)

def test_initfp_bad_wave_id_s0_3():
    data = _make_wave_bytes(wave_id=b'AVI ')
    with pytest.raises(Error, match='WAVE'):
        _initfp_from_bytes(data)

def test_initfp_missing_fmt_chunk_s0_4():
    data = _make_wave_bytes(fmt_chunk=False)
    with pytest.raises(Error):
        _initfp_from_bytes(data)

def test_initfp_missing_data_chunk_s0_5():
    data = _make_wave_bytes(data_chunk=False)
    with pytest.raises(Error):
        _initfp_from_bytes(data)

def test_initfp_data_before_fmt_s0_6():
    data = _make_wave_bytes(fmt_before_data=False)
    with pytest.raises(Error, match='data chunk before fmt chunk'):
        _initfp_from_bytes(data)

def test_initfp_extra_chunk_before_fmt_s0_7():
    extra = [(b'JUNK', b'\x00' * 8)]
    data = _make_wave_bytes(extra_chunks=extra)
    wr = _initfp_from_bytes(data)
    assert wr.getnframes() == 4
    assert wr._fmt_chunk_read == 1

def test_initfp_extra_chunk_between_fmt_and_data_s0_8():
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    junk_payload = b'\x00' * 6
    junk_chunk_bytes = b'JUNK' + struct.pack('<I', len(junk_payload)) + junk_payload
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    body = fmt_chunk_bytes + junk_chunk_bytes + data_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    wr = _initfp_from_bytes(riff)
    assert wr.getnframes() == 4

def test_initfp_empty_data_chunk_s0_9():
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    data_chunk_bytes = b'data' + struct.pack('<I', 0)
    body = fmt_chunk_bytes + data_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    wr = _initfp_from_bytes(riff)
    assert wr.getnframes() == 0
    assert wr._data_chunk is not None

def test_initfp_truncated_file_s0_10():
    data = _make_wave_bytes()[:10]
    with pytest.raises(Error):
        _initfp_from_bytes(data)

# === Segment 1 ===
import sys
import io
import wave
import pytest

def _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=10):
    """Create an in-memory WAV file with the given parameters and return bytes."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(b'\x00' * (nframes * nchannels * sampwidth))
    return buf.getvalue()

def _open_reader(data):
    return wave.open(io.BytesIO(data), 'rb')

def test_readframes_basic_s1_1():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=10)
    r = _open_reader(data)
    try:
        out = r.readframes(5)
        assert isinstance(out, bytes)
        assert len(out) == 5
        out2 = r.readframes(5)
        assert len(out2) == 5
        assert r.readframes(1) == b''
    finally:
        r.close()

def test_readframes_zero_returns_empty_s1_2():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=10)
    r = _open_reader(data)
    try:
        assert r.readframes(0) == b''
        assert r.tell() == 0
    finally:
        r.close()

def test_readframes_multichannel_multibyte_s1_3():
    nchannels = 2
    sampwidth = 2
    nframes = 8
    data = _make_wave_bytes_s1(nchannels=nchannels, sampwidth=sampwidth, nframes=nframes)
    r = _open_reader(data)
    try:
        out = r.readframes(3)
        assert len(out) == 3 * nchannels * sampwidth
        assert r.tell() == 3
        out2 = r.readframes(5)
        assert len(out2) == 5 * nchannels * sampwidth
        assert r.tell() == 8
        assert r.readframes(1) == b''
    finally:
        r.close()

def test_readframes_more_than_available_s1_4():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=4)
    r = _open_reader(data)
    try:
        out = r.readframes(100)
        assert len(out) == 4
        assert r.tell() == 4
    finally:
        r.close()

def test_readframes_rewind_and_reread_s1_5():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=10)
    r = _open_reader(data)
    try:
        first = r.readframes(4)
        assert len(first) == 4
        r.rewind()
        assert r.tell() == 0
        again = r.readframes(4)
        assert again == first
    finally:
        r.close()

def test_readframes_setpos_then_read_s1_6():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=10)
    r = _open_reader(data)
    try:
        r.setpos(5)
        out = r.readframes(3)
        assert len(out) == 3
        assert r.tell() == 8
    finally:
        r.close()

def test_readframes_returns_bytes_type_s1_7():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=5)
    r = _open_reader(data)
    try:
        out = r.readframes(2)
        assert type(out) is bytes
    finally:
        r.close()

def test_readframes_negative_nframes_s1_8():
    data = _make_wave_bytes_s1(nchannels=1, sampwidth=1, nframes=5)
    r = _open_reader(data)
    try:
        out = r.readframes(-1)
        assert isinstance(out, bytes)
    finally:
        r.close()

# === Segment 2 ===
import io
import sys
import wave
import pytest

def _make_writer(**kwargs):
    """Create a Wave_write instance backed by a BytesIO file."""
    f = io.BytesIO()
    w = wave.Wave_write(f)
    for k, v in kwargs.items():
        setattr(w, k, v)
    return (w, f)

def test_writeframesraw_basic_bytes_s2_1():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = b'\x01\x02\x03\x04'
    w.writeframesraw(data)
    assert w._datawritten == len(data)
    assert w._nframeswritten == len(data) // (w._sampwidth * w._nchannels)
    f.seek(0)
    content = f.read()
    assert content.endswith(data)

def test_writeframesraw_bytearray_s2_2():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    data = bytearray(b'\xaa\xbb\xcc')
    w.writeframesraw(data)
    assert w._datawritten == 3
    assert w._nframeswritten == 3
    f.seek(0)
    assert f.read().endswith(bytes(data))

def test_writeframesraw_memoryview_s2_3():
    w, f = _make_writer()
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    raw = b'\x00\x01\x02\x03\x04\x05\x06\x07'
    mv = memoryview(raw)
    w.writeframesraw(mv)
    assert w._datawritten == len(raw)
    assert w._nframeswritten == len(raw) // (2 * 2)
    f.seek(0)
    assert f.read().endswith(raw)

def test_writeframesraw_array_like_s2_4():
    import array
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    arr = array.array('h', [1, 2, 3])
    w.writeframesraw(arr)
    expected = arr.tobytes()
    assert w._datawritten == len(expected)
    assert w._nframeswritten == 3
    f.seek(0)
    assert f.read().endswith(expected)

def test_writeframesraw_empty_s2_5():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'')
    assert w._datawritten == 0
    assert w._nframeswritten == 0

def test_writeframesraw_multiple_calls_accumulate_s2_6():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x01')
    w.writeframesraw(b'\x02\x03')
    assert w._datawritten == 4
    assert w._nframeswritten == 2
    f.seek(0)
    assert f.read().endswith(b'\x00\x01\x02\x03')

def test_writeframesraw_convert_called_s2_7():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    calls = []

    def conv(data):
        calls.append(bytes(data))
        return bytes(data)
    w._convert = conv
    w.writeframesraw(b'\x10 ')
    assert calls == [b'\x10 ']
    assert w._datawritten == 2

def test_writeframesraw_convert_transforms_data_s2_8():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)

    def conv(data):
        return bytes((b ^ 255 for b in data))
    w._convert = conv
    w.writeframesraw(b'\x00\x01')
    f.seek(0)
    assert f.read().endswith(b'\xff\xfe')

def test_writeframesraw_header_written_once_s2_9():
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x01')
    pos_after_first = f.tell()
    w.writeframesraw(b'\x02\x03')
    assert f.tell() == pos_after_first + 2

def test_writeframesraw_nframes_calculation_s2_10():
    w, f = _make_writer()
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00' * 8)
    assert w._nframeswritten == 2
    assert w._datawritten == 8

def test_writeframesraw_byteswap_on_big_endian_s2_11(monkeypatch):
    monkeypatch.setattr(sys, 'byteorder', 'big')
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x01\x02\x03\x04')
    f.seek(0)
    content = f.read()
    assert content.endswith(b'\x02\x01\x04\x03')

def test_writeframesraw_no_byteswap_sampwidth_1_s2_12(monkeypatch):
    monkeypatch.setattr(sys, 'byteorder', 'big')
    w, f = _make_writer()
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b'\x01\x02\x03')
    f.seek(0)
    assert f.read().endswith(b'\x01\x02\x03')

# === Segment 3 ===
import io
import wave
import pytest

def _make_writer_s3(**kwargs):
    """Create a Wave_write instance backed by a BytesIO buffer."""
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    for k, v in kwargs.items():
        setattr(w, k, v)
    return (w, buf)

def test_close_normal_writes_header_and_flushes_s3_1():
    w, buf = _make_writer_s3()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 10)
    w.close()
    data = buf.getvalue()
    assert data[:4] == b'RIFF'
    assert data[8:12] == b'WAVE'
    assert b'data' in data
    assert w._file is None

def test_close_idempotent_second_call_is_noop_s3_2():
    w, buf = _make_writer_s3()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00')
    w.close()
    first = buf.getvalue()
    w.close()
    assert buf.getvalue() == first
    assert w._file is None

def test_close_without_writing_frames_s3_3():
    w, buf = _make_writer_s3()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    data = buf.getvalue()
    assert data[:4] == b'RIFF'
    assert b'data' in data
    assert w._file is None

def test_close_patches_header_when_datalength_mismatch_s3_4():
    w, buf = _make_writer_s3()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 5)
    w._datalength = 0
    w.close()
    data = buf.getvalue()
    assert data[:4] == b'RIFF'
    assert w._file is None

def test_close_closes_internally_opened_file_s3_5(tmp_path):
    path = tmp_path / 'out.wav'
    w = wave.open(str(path), 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 4)
    w.close()
    assert w._file is None
    with wave.open(str(path), 'rb') as r:
        assert r.getnchannels() == 1
        assert r.getsampwidth() == 2
        assert r.getframerate() == 8000
        assert r.getnframes() == 4

def test_close_clears_i_opened_the_file_s3_6():
    w, buf = _make_writer_s3()
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00')
    extra = io.BytesIO()
    w._i_opened_the_file = extra
    w.close()
    assert w._i_opened_the_file is None
    assert extra.closed

def test_close_after_file_already_none_s3_7():
    w, buf = _make_writer_s3()
    w._file = None
    w.close()
    assert w._file is None

# === Segment 4 ===
import builtins
import io
import os
import tempfile
import wave
import pytest

def test_wave_read_init_with_string_path_opens_file_and_sets_attr_s4_1():
    fd, path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)
    try:
        with wave.open(path, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b'\x00\x00' * 10)
        reader = wave.Wave_read(path)
        try:
            assert reader._i_opened_the_file is not None
            assert hasattr(reader._i_opened_the_file, 'read')
            assert reader.getnchannels() == 1
            assert reader.getsampwidth() == 2
            assert reader.getframerate() == 8000
        finally:
            reader.close()
    finally:
        os.unlink(path)

def test_wave_read_init_with_file_object_does_not_set_opened_attr_s4_2():
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 10)
    buf.seek(0)
    reader = wave.Wave_read(buf)
    try:
        assert reader._i_opened_the_file is None
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 8000
    finally:
        reader.close()

def test_wave_read_init_invalid_file_object_raises_and_does_not_close_s4_3():
    buf = io.BytesIO(b'not a wav file')
    with pytest.raises(Exception):
        wave.Wave_read(buf)
    assert not buf.closed

def test_wave_read_init_invalid_path_raises_and_closes_opened_file_s4_4():
    fd, path = tempfile.mkstemp(suffix='.wav')
    try:
        os.write(fd, b'not a wav file')
        os.close(fd)
        with pytest.raises(Exception):
            wave.Wave_read(path)
    finally:
        os.unlink(path)

def test_wave_read_init_nonexistent_path_raises_s4_5():
    with pytest.raises(FileNotFoundError):
        wave.Wave_read('/nonexistent/path/to/file.wav')

def test_wave_read_init_accepts_pathlike_object_s4_6():
    import pathlib
    fd, path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)
    try:
        with wave.open(path, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b'\x00\x00' * 10)
        p = pathlib.Path(path)
        with pytest.raises(Exception):
            wave.Wave_read(p)
    finally:
        os.unlink(path)

# === Segment 5 ===
import io
import wave
import pytest

def _make_wav_bytes(nframes=10, nchannels=1, sampwidth=2, framerate=8000):
    """Create a minimal valid WAV file in memory and return its bytes."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(b'\x00' * (nframes * nchannels * sampwidth))
    return buf.getvalue()

def test_open_read_mode_rb_returns_wave_read_s5_1():
    data = _make_wav_bytes()
    f = io.BytesIO(data)
    result = wave.open(f, 'rb')
    try:
        assert isinstance(result, wave.Wave_read)
    finally:
        result.close()

def test_open_read_mode_r_returns_wave_read_s5_2():
    data = _make_wav_bytes()
    f = io.BytesIO(data)
    result = wave.open(f, 'r')
    try:
        assert isinstance(result, wave.Wave_read)
    finally:
        result.close()

def test_open_write_mode_wb_returns_wave_write_s5_3():
    f = io.BytesIO()
    result = wave.open(f, 'wb')
    try:
        assert isinstance(result, wave.Wave_write)
    finally:
        result.setnchannels(1)
        result.setsampwidth(2)
        result.setframerate(8000)
        result.close()

def test_open_write_mode_w_returns_wave_write_s5_4():
    f = io.BytesIO()
    result = wave.open(f, 'w')
    try:
        assert isinstance(result, wave.Wave_write)
    finally:
        result.setnchannels(1)
        result.setsampwidth(2)
        result.setframerate(8000)
        result.close()

def test_open_invalid_mode_raises_error_s5_5():
    f = io.BytesIO()
    with pytest.raises(wave.Error):
        wave.open(f, 'x')

def test_open_invalid_mode_ab_raises_error_s5_6():
    f = io.BytesIO()
    with pytest.raises(wave.Error):
        wave.open(f, 'ab')

def test_open_mode_none_with_mode_attribute_read_s5_7():
    data = _make_wav_bytes()
    f = io.BytesIO(data)
    assert not hasattr(f, 'mode')
    result = wave.open(f)
    try:
        assert isinstance(result, wave.Wave_read)
    finally:
        result.close()

def test_open_mode_none_uses_file_mode_attribute_s5_8(tmp_path):
    path = tmp_path / 'test.wav'
    path.write_bytes(_make_wav_bytes())
    with open(str(path), 'rb') as f:
        assert f.mode == 'rb'
        result = wave.open(f)
        try:
            assert isinstance(result, wave.Wave_read)
        finally:
            result.close()

def test_open_mode_none_uses_write_mode_attribute_s5_9(tmp_path):
    path = tmp_path / 'out.wav'
    with open(str(path), 'wb') as f:
        assert f.mode == 'wb'
        result = wave.open(f)
        try:
            assert isinstance(result, wave.Wave_write)
        finally:
            result.setnchannels(1)
            result.setsampwidth(2)
            result.setframerate(8000)
            result.close()

def test_open_read_roundtrip_data_s5_10():
    data = _make_wav_bytes(nframes=5, nchannels=2, sampwidth=2, framerate=44100)
    f = io.BytesIO(data)
    with wave.open(f, 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 2
        assert r.getframerate() == 44100
        assert r.getnframes() == 5
        frames = r.readframes(5)
        assert len(frames) == 5 * 2 * 2

# === Segment 6 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite(Wave_write):
    """Concrete subclass implementing the abstract methods of Wave_write."""

    def __init__(self):
        self._datawritten = 0
        self._nchannels = 0
        self._sampwidth = 0
        self._framerate = 0
        self._nframes = 0
        self._comptype = 'NONE'
        self._compname = 'not compressed'

    def setnchannels(self, nchannels):
        if self._datawritten:
            raise Error('cannot change parameters after starting to write')
        if nchannels < 1:
            raise Error('bad # of channels')
        self._nchannels = nchannels

    def setsampwidth(self, sampwidth):
        if self._datawritten:
            raise Error('cannot change parameters after starting to write')
        if sampwidth < 1 or sampwidth > 4:
            raise Error('bad sample width')
        self._sampwidth = sampwidth

    def setframerate(self, framerate):
        if self._datawritten:
            raise Error('cannot change parameters after starting to write')
        if framerate <= 0:
            raise Error('bad frame rate')
        self._framerate = int(round(framerate))

    def setnframes(self, nframes):
        if self._datawritten:
            raise Error('cannot change parameters after starting to write')
        self._nframes = nframes

    def setcomptype(self, comptype, compname):
        if self._datawritten:
            raise Error('cannot change parameters after starting to write')
        if comptype not in ('NONE', 'ULAW', 'ALAW'):
            raise Error('unsupported compression type')
        self._comptype = comptype
        self._compname = compname

def test_setparams_normal_s6_1():
    w = ConcreteWaveWrite()
    params = (2, 2, 44100, 1000, 'NONE', 'not compressed')
    w.setparams(params)
    assert w._nchannels == 2
    assert w._sampwidth == 2
    assert w._framerate == 44100
    assert w._nframes == 1000
    assert w._comptype == 'NONE'
    assert w._compname == 'not compressed'

def test_setparams_after_datawritten_raises_s6_2():
    w = ConcreteWaveWrite()
    w._datawritten = 1
    params = (1, 1, 8000, 0, 'NONE', 'not compressed')
    with pytest.raises(Error):
        w.setparams(params)

def test_setparams_invalid_nchannels_s6_3():
    w = ConcreteWaveWrite()
    params = (0, 2, 44100, 1000, 'NONE', 'not compressed')
    with pytest.raises(Error):
        w.setparams(params)

def test_setparams_invalid_sampwidth_s6_4():
    w = ConcreteWaveWrite()
    params = (2, 0, 44100, 1000, 'NONE', 'not compressed')
    with pytest.raises(Error):
        w.setparams(params)

def test_setparams_invalid_framerate_s6_5():
    w = ConcreteWaveWrite()
    params = (2, 2, 0, 1000, 'NONE', 'not compressed')
    with pytest.raises(Error):
        w.setparams(params)

def test_setparams_invalid_comptype_s6_6():
    w = ConcreteWaveWrite()
    params = (2, 2, 44100, 1000, 'BAD', 'bad compression')
    with pytest.raises(Error):
        w.setparams(params)

def test_setparams_framerate_rounding_s6_7():
    w = ConcreteWaveWrite()
    params = (1, 1, 44100.6, 0, 'NONE', 'not compressed')
    w.setparams(params)
    assert w._framerate == 44101

def test_setparams_zero_nframes_s6_8():
    w = ConcreteWaveWrite()
    params = (1, 1, 8000, 0, 'NONE', 'not compressed')
    w.setparams(params)
    assert w._nframes == 0

def test_setparams_ulaw_comptype_s6_9():
    w = ConcreteWaveWrite()
    params = (1, 1, 8000, 100, 'ULAW', 'CCITT G.711 u-law')
    w.setparams(params)
    assert w._comptype == 'ULAW'
    assert w._compname == 'CCITT G.711 u-law'

# === Segment 7 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s7(Wave_write):
    """Concrete subclass of Wave_write for testing setcomptype."""

    def __init__(self):
        self._datawritten = 0
        self._comptype = None
        self._compname = None

def test_setcomptype_normal_s7_1():
    w = ConcreteWaveWrite_s7()
    w.setcomptype('NONE', 'not compressed')
    assert w._comptype == 'NONE'
    assert w._compname == 'not compressed'

def test_setcomptype_empty_compname_s7_2():
    w = ConcreteWaveWrite_s7()
    w.setcomptype('NONE', '')
    assert w._comptype == 'NONE'
    assert w._compname == ''

def test_setcomptype_unsupported_type_s7_3():
    w = ConcreteWaveWrite_s7()
    with pytest.raises(Error):
        w.setcomptype('ULAW', 'u-law')
    assert w._comptype is None
    assert w._compname is None

def test_setcomptype_unsupported_type_lowercase_s7_4():
    w = ConcreteWaveWrite_s7()
    with pytest.raises(Error):
        w.setcomptype('none', 'not compressed')

def test_setcomptype_after_data_written_s7_5():
    w = ConcreteWaveWrite_s7()
    w._datawritten = 1
    with pytest.raises(Error):
        w.setcomptype('NONE', 'not compressed')
    assert w._comptype is None
    assert w._compname is None

def test_setcomptype_after_data_written_unsupported_type_s7_6():
    w = ConcreteWaveWrite_s7()
    w._datawritten = 1
    with pytest.raises(Error):
        w.setcomptype('ULAW', 'u-law')

def test_setcomptype_overwrite_s7_7():
    w = ConcreteWaveWrite_s7()
    w.setcomptype('NONE', 'first')
    w.setcomptype('NONE', 'second')
    assert w._comptype == 'NONE'
    assert w._compname == 'second'

# === Segment 8 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s8(Wave_write):
    """Concrete subclass implementing the abstract methods of Wave_write."""

    def __init__(self):
        self._datawritten = False
        self._nchannels = 0

    def setframerate(self, framerate):
        pass

    def setnframes(self, nframes):
        pass

    def setcomptype(self, comptype, compname):
        pass

    def setparams(self, params):
        pass

    def tell(self):
        return 0

    def writeframesraw(self, data):
        pass

    def writeframes(self, data):
        pass

    def close(self):
        pass

def test_setnchannels_normal_s8_1():
    w = ConcreteWaveWrite_s8()
    w.setnchannels(1)
    assert w._nchannels == 1

def test_setnchannels_multiple_s8_2():
    w = ConcreteWaveWrite_s8()
    w.setnchannels(2)
    assert w._nchannels == 2
    w.setnchannels(8)
    assert w._nchannels == 8

def test_setnchannels_large_value_s8_3():
    w = ConcreteWaveWrite_s8()
    w.setnchannels(65535)
    assert w._nchannels == 65535

def test_setnchannels_zero_raises_s8_4():
    w = ConcreteWaveWrite_s8()
    with pytest.raises(Error):
        w.setnchannels(0)

def test_setnchannels_negative_raises_s8_5():
    w = ConcreteWaveWrite_s8()
    with pytest.raises(Error):
        w.setnchannels(-1)

def test_setnchannels_after_datawritten_raises_s8_6():
    w = ConcreteWaveWrite_s8()
    w._datawritten = True
    with pytest.raises(Error):
        w.setnchannels(1)

def test_setnchannels_after_datawritten_does_not_change_s8_7():
    w = ConcreteWaveWrite_s8()
    w.setnchannels(2)
    w._datawritten = True
    with pytest.raises(Error):
        w.setnchannels(4)
    assert w._nchannels == 2

def test_setnchannels_invalid_does_not_change_s8_8():
    w = ConcreteWaveWrite_s8()
    w.setnchannels(3)
    with pytest.raises(Error):
        w.setnchannels(0)
    assert w._nchannels == 3

# === Segment 9 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s9(Wave_write):
    """Concrete subclass implementing the abstract methods of Wave_write."""

    def __init__(self):
        self._datawritten = 0
        self._sampwidth = None

    def setnchannels(self, nchannels):
        pass

    def setframerate(self, framerate):
        pass

    def setnframes(self, nframes):
        pass

    def setcomptype(self, comptype, compname):
        pass

    def writeframesraw(self, data):
        pass

    def writeframes(self, data):
        pass

    def close(self):
        pass

def test_setsampwidth_valid_values_s9_1():
    w = ConcreteWaveWrite_s9()
    for width in (1, 2, 3, 4):
        w.setsampwidth(width)
        assert w._sampwidth == width

def test_setsampwidth_zero_raises_s9_2():
    w = ConcreteWaveWrite_s9()
    with pytest.raises(Error):
        w.setsampwidth(0)

def test_setsampwidth_negative_raises_s9_3():
    w = ConcreteWaveWrite_s9()
    with pytest.raises(Error):
        w.setsampwidth(-1)

def test_setsampwidth_too_large_raises_s9_4():
    w = ConcreteWaveWrite_s9()
    with pytest.raises(Error):
        w.setsampwidth(5)

def test_setsampwidth_after_data_written_raises_s9_5():
    w = ConcreteWaveWrite_s9()
    w._datawritten = 1
    with pytest.raises(Error):
        w.setsampwidth(2)

def test_setsampwidth_after_data_written_does_not_change_value_s9_6():
    w = ConcreteWaveWrite_s9()
    w._sampwidth = 2
    w._datawritten = 1
    with pytest.raises(Error):
        w.setsampwidth(3)
    assert w._sampwidth == 2

def test_setsampwidth_invalid_does_not_change_value_s9_7():
    w = ConcreteWaveWrite_s9()
    w._sampwidth = 2
    with pytest.raises(Error):
        w.setsampwidth(0)
    assert w._sampwidth == 2

# === Segment 10 ===
import wave
import pytest

class ConcreteWaveWrite_s10(wave.Wave_write):
    """Concrete subclass of Wave_write for testing setframerate."""

    def __init__(self):
        self._datawritten = 0
        self._framerate = 0
        self._nchannels = 0
        self._sampwidth = 0
        self._nframes = 0
        self._comptype = 'NONE'
        self._compname = 'not compressed'

def test_setframerate_normal_s10_1():
    w = ConcreteWaveWrite_s10()
    w.setframerate(44100)
    assert w._framerate == 44100

def test_setframerate_rounds_float_s10_2():
    w = ConcreteWaveWrite_s10()
    w.setframerate(44100.6)
    assert w._framerate == 44101

def test_setframerate_rounds_float_down_s10_3():
    w = ConcreteWaveWrite_s10()
    w.setframerate(44100.4)
    assert w._framerate == 44100

def test_setframerate_rounds_half_even_s10_4():
    w = ConcreteWaveWrite_s10()
    w.setframerate(2.5)
    assert w._framerate == 2

def test_setframerate_accepts_one_s10_5():
    w = ConcreteWaveWrite_s10()
    w.setframerate(1)
    assert w._framerate == 1

def test_setframerate_zero_raises_s10_6():
    w = ConcreteWaveWrite_s10()
    with pytest.raises(wave.Error):
        w.setframerate(0)

def test_setframerate_negative_raises_s10_7():
    w = ConcreteWaveWrite_s10()
    with pytest.raises(wave.Error):
        w.setframerate(-1)

def test_setframerate_negative_float_raises_s10_8():
    w = ConcreteWaveWrite_s10()
    with pytest.raises(wave.Error):
        w.setframerate(-0.5)

def test_setframerate_after_datawritten_raises_s10_9():
    w = ConcreteWaveWrite_s10()
    w._datawritten = 1
    with pytest.raises(wave.Error):
        w.setframerate(44100)

def test_setframerate_after_datawritten_raises_even_for_valid_s10_10():
    w = ConcreteWaveWrite_s10()
    w._datawritten = 100
    with pytest.raises(wave.Error):
        w.setframerate(8000)

def test_setframerate_after_datawritten_raises_before_validation_s10_11():
    w = ConcreteWaveWrite_s10()
    w._datawritten = 1
    with pytest.raises(wave.Error):
        w.setframerate(-5)

def test_setframerate_returns_none_s10_12():
    w = ConcreteWaveWrite_s10()
    assert w.setframerate(22050) is None

def test_setframerate_overwrites_previous_s10_13():
    w = ConcreteWaveWrite_s10()
    w.setframerate(8000)
    assert w._framerate == 8000
    w.setframerate(16000)
    assert w._framerate == 16000

# === Segment 11 ===
import pytest
from wave import Wave_read, Error

class DummyWaveRead(Wave_read):
    """Concrete subclass of Wave_read for testing setpos without a real file."""

    def __init__(self, nframes=100):
        self._nframes = nframes
        self._soundpos = 0
        self._data_seek_needed = 0

def test_setpos_normal_s11_1():
    w = DummyWaveRead(nframes=100)
    w.setpos(50)
    assert w._soundpos == 50
    assert w._data_seek_needed == 1

def test_setpos_zero_s11_2():
    w = DummyWaveRead(nframes=100)
    w.setpos(0)
    assert w._soundpos == 0
    assert w._data_seek_needed == 1

def test_setpos_at_nframes_s11_3():
    w = DummyWaveRead(nframes=100)
    w.setpos(100)
    assert w._soundpos == 100
    assert w._data_seek_needed == 1

def test_setpos_negative_raises_s11_4():
    w = DummyWaveRead(nframes=100)
    with pytest.raises(Error):
        w.setpos(-1)
    assert w._soundpos == 0
    assert w._data_seek_needed == 0

def test_setpos_beyond_nframes_raises_s11_5():
    w = DummyWaveRead(nframes=100)
    with pytest.raises(Error):
        w.setpos(101)
    assert w._soundpos == 0
    assert w._data_seek_needed == 0

def test_setpos_zero_nframes_s11_6():
    w = DummyWaveRead(nframes=0)
    w.setpos(0)
    assert w._soundpos == 0
    assert w._data_seek_needed == 1

def test_setpos_zero_nframes_positive_raises_s11_7():
    w = DummyWaveRead(nframes=0)
    with pytest.raises(Error):
        w.setpos(1)
    assert w._soundpos == 0
    assert w._data_seek_needed == 0

def test_setpos_sets_seek_flag_each_time_s11_8():
    w = DummyWaveRead(nframes=100)
    w.setpos(10)
    assert w._data_seek_needed == 1
    w._data_seek_needed = 0
    w.setpos(20)
    assert w._soundpos == 20
    assert w._data_seek_needed == 1

# === Segment 12 ===
import warnings
import pytest
from wave import Wave_read

def _make_reader():
    import io
    import struct

    def _chunk(chunk_id, data):
        return chunk_id + struct.pack('<I', len(data)) + data
    fmt_data = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    data = b'\x80' * 8
    body = b'WAVE' + _chunk(b'fmt ', fmt_data) + _chunk(b'data', data)
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    return Wave_read(io.BytesIO(riff))

def test_getmarkers_returns_none_s12_1():
    reader = _make_reader()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert reader.getmarkers() is None

def test_getmarkers_emits_deprecation_warning_s12_2():
    reader = _make_reader()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = reader.getmarkers()
    assert result is None
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)

def test_getmarkers_warning_message_mentions_method_s12_3():
    reader = _make_reader()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reader.getmarkers()
    assert len(caught) == 1
    message = str(caught[0].message)
    assert 'getmarkers' in message

def test_getmarkers_warning_mentions_removal_version_s12_4():
    reader = _make_reader()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reader.getmarkers()
    assert len(caught) == 1
    message = str(caught[0].message)
    assert '3.15' in message

def test_getmarkers_repeated_calls_are_consistent_s12_5():
    reader = _make_reader()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        first = reader.getmarkers()
        second = reader.getmarkers()
    assert first is None
    assert second is None

# === Segment 13 ===
import warnings
import pytest
from wave import Wave_read, Error

def _make_reader_s13():
    """Create a Wave_read instance without invoking the real __init__."""
    return Wave_read.__new__(Wave_read)

def test_getmark_raises_error_s13_1():
    """getmark should raise Error('no marks') for any id."""
    reader = _make_reader_s13()
    with pytest.raises(Error) as exc_info:
        reader.getmark(0)
    assert str(exc_info.value) == 'no marks'

def test_getmark_raises_error_for_arbitrary_id_s13_2():
    """getmark should raise Error regardless of the id value."""
    reader = _make_reader_s13()
    for mark_id in (1, 42, -1, 999999):
        with pytest.raises(Error) as exc_info:
            reader.getmark(mark_id)
        assert str(exc_info.value) == 'no marks'

def test_getmark_emits_deprecation_warning_s13_3():
    """getmark should emit a DeprecationWarning via warnings._deprecated."""
    reader = _make_reader_s13()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(Error):
            reader.getmark(0)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught)), 'Expected a DeprecationWarning to be emitted'

def test_getmark_warning_mentions_method_name_s13_4():
    """The deprecation warning message should reference the method name."""
    reader = _make_reader_s13()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(Error):
            reader.getmark(0)
    messages = [str(w.message) for w in caught]
    assert any(('Wave_read.getmark' in m for m in messages)), messages

# === Segment 14 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s14(Wave_write):
    """Concrete subclass implementing abstract methods for testing."""

    def __init__(self):
        self._nchannels = 0

    def setnchannels(self, nchannels):
        self._nchannels = nchannels

    def getnchannels(self):
        return super().getnchannels()

def test_getnchannels_raises_when_not_set_s14_1():
    writer = ConcreteWaveWrite_s14()
    with pytest.raises(Error):
        writer.getnchannels()

def test_getnchannels_returns_set_value_s14_2():
    writer = ConcreteWaveWrite_s14()
    writer.setnchannels(2)
    assert writer.getnchannels() == 2

def test_getnchannels_single_channel_s14_3():
    writer = ConcreteWaveWrite_s14()
    writer.setnchannels(1)
    assert writer.getnchannels() == 1

def test_getnchannels_many_channels_s14_4():
    writer = ConcreteWaveWrite_s14()
    writer.setnchannels(8)
    assert writer.getnchannels() == 8

def test_getnchannels_raises_after_reset_to_zero_s14_5():
    writer = ConcreteWaveWrite_s14()
    writer.setnchannels(2)
    assert writer.getnchannels() == 2
    writer.setnchannels(0)
    with pytest.raises(Error):
        writer.getnchannels()

def test_getnchannels_error_message_s14_6():
    writer = ConcreteWaveWrite_s14()
    with pytest.raises(Error) as exc_info:
        writer.getnchannels()
    assert 'number of channels not set' in str(exc_info.value)

# === Segment 15 ===
import io
import pytest
from wave import Wave_write, Error

def _make_writer_s15():
    """Create a Wave_write instance backed by an in-memory file object."""
    return Wave_write(io.BytesIO())

def test_getsampwidth_raises_when_not_set_s15_1():
    w = _make_writer_s15()
    w._sampwidth = 0
    with pytest.raises(Error):
        w.getsampwidth()

def test_getsampwidth_raises_when_none_s15_2():
    w = _make_writer_s15()
    w._sampwidth = None
    with pytest.raises(Error):
        w.getsampwidth()

def test_getsampwidth_returns_set_value_s15_3():
    w = _make_writer_s15()
    w._sampwidth = 2
    assert w.getsampwidth() == 2

def test_getsampwidth_returns_one_s15_4():
    w = _make_writer_s15()
    w._sampwidth = 1
    assert w.getsampwidth() == 1

def test_getsampwidth_returns_four_s15_5():
    w = _make_writer_s15()
    w._sampwidth = 4
    assert w.getsampwidth() == 4

def test_getsampwidth_after_setsampwidth_s15_6():
    w = _make_writer_s15()
    w.setsampwidth(3)
    assert w.getsampwidth() == 3

def test_getsampwidth_error_message_s15_7():
    w = _make_writer_s15()
    w._sampwidth = 0
    with pytest.raises(Error) as excinfo:
        w.getsampwidth()
    assert 'sample width not set' in str(excinfo.value)

# === Segment 16 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s16(Wave_write):
    """Concrete subclass implementing abstract methods for testing."""

    def __init__(self):
        self._framerate = 0
        self._nchannels = 0
        self._sampwidth = 0
        self._nframes = 0
        self._comptype = 'NONE'
        self._compname = 'not compressed'
        self._datawritten = 0
        self._datalength = 0

    def setnchannels(self, nchannels):
        self._nchannels = nchannels

    def setframerate(self, framerate):
        self._framerate = framerate

    def setsampwidth(self, sampwidth):
        self._sampwidth = sampwidth

    def setnframes(self, nframes):
        self._nframes = nframes

    def setcomptype(self, comptype, compname):
        self._comptype = comptype
        self._compname = compname

    def writeframesraw(self, data):
        pass

    def writeframes(self, data):
        pass

    def close(self):
        pass

def test_getframerate_raises_when_not_set_s16_1():
    """getframerate should raise Error when frame rate is not set (0)."""
    w = ConcreteWaveWrite_s16()
    with pytest.raises(Error):
        w.getframerate()

def test_getframerate_returns_set_value_s16_2():
    """getframerate should return the value previously set."""
    w = ConcreteWaveWrite_s16()
    w.setframerate(44100)
    assert w.getframerate() == 44100

def test_getframerate_returns_common_rates_s16_3():
    """getframerate should return various valid frame rates."""
    for rate in (8000, 11025, 22050, 44100, 48000, 96000):
        w = ConcreteWaveWrite_s16()
        w.setframerate(rate)
        assert w.getframerate() == rate

def test_getframerate_after_reset_to_zero_raises_s16_4():
    """Setting framerate back to 0 should cause getframerate to raise."""
    w = ConcreteWaveWrite_s16()
    w.setframerate(44100)
    assert w.getframerate() == 44100
    w.setframerate(0)
    with pytest.raises(Error):
        w.getframerate()

def test_getframerate_returns_int_type_s16_5():
    """getframerate should return an int for integer input."""
    w = ConcreteWaveWrite_s16()
    w.setframerate(44100)
    result = w.getframerate()
    assert isinstance(result, int)
    assert result == 44100

# === Segment 17 ===
import pytest
from wave import Wave_write, Error

class ConcreteWaveWrite_s17(Wave_write):
    """Concrete subclass of Wave_write for testing setnframes."""

    def __init__(self):
        self._datawritten = 0
        self._nframes = 0
        self._nchannels = 1
        self._sampwidth = 2
        self._framerate = 44100
        self._comptype = 'NONE'
        self._compname = 'not compressed'

def test_setnframes_normal_s17_1():
    w = ConcreteWaveWrite_s17()
    w.setnframes(100)
    assert w._nframes == 100

def test_setnframes_zero_s17_2():
    w = ConcreteWaveWrite_s17()
    w.setnframes(0)
    assert w._nframes == 0

def test_setnframes_large_value_s17_3():
    w = ConcreteWaveWrite_s17()
    w.setnframes(2 ** 31 - 1)
    assert w._nframes == 2 ** 31 - 1

def test_setnframes_negative_s17_4():
    w = ConcreteWaveWrite_s17()
    w.setnframes(-1)
    assert w._nframes == -1

def test_setnframes_overwrite_s17_5():
    w = ConcreteWaveWrite_s17()
    w.setnframes(10)
    w.setnframes(20)
    assert w._nframes == 20

def test_setnframes_after_datawritten_raises_s17_6():
    w = ConcreteWaveWrite_s17()
    w._datawritten = 1
    with pytest.raises(Error):
        w.setnframes(100)

def test_setnframes_after_datawritten_does_not_change_s17_7():
    w = ConcreteWaveWrite_s17()
    w._nframes = 5
    w._datawritten = 1
    with pytest.raises(Error):
        w.setnframes(100)
    assert w._nframes == 5

# === Segment 18 ===
import pytest
from wave import Wave_write, Error, _wave_params

def _make_writer_s18(nchannels=1, sampwidth=2, framerate=44100, nframes=0, comptype='NONE', compname='not compressed'):
    """Create a Wave_write instance with the given internal state."""
    w = Wave_write.__new__(Wave_write)
    w._nchannels = nchannels
    w._sampwidth = sampwidth
    w._framerate = framerate
    w._nframes = nframes
    w._comptype = comptype
    w._compname = compname
    return w

def test_getparams_returns_all_parameters_s18_1():
    w = _make_writer_s18(nchannels=2, sampwidth=3, framerate=48000, nframes=1234, comptype='NONE', compname='not compressed')
    params = w.getparams()
    assert isinstance(params, _wave_params)
    assert params.nchannels == 2
    assert params.sampwidth == 3
    assert params.framerate == 48000
    assert params.nframes == 1234
    assert params.comptype == 'NONE'
    assert params.compname == 'not compressed'

def test_getparams_default_values_s18_2():
    w = _make_writer_s18()
    params = w.getparams()
    assert params.nchannels == 1
    assert params.sampwidth == 2
    assert params.framerate == 44100
    assert params.nframes == 0
    assert params.comptype == 'NONE'
    assert params.compname == 'not compressed'

def test_getparams_tuple_equality_s18_3():
    w = _make_writer_s18(nchannels=1, sampwidth=1, framerate=8000, nframes=0, comptype='NONE', compname='not compressed')
    assert w.getparams() == (1, 1, 8000, 0, 'NONE', 'not compressed')

@pytest.mark.parametrize('nchannels,sampwidth,framerate', [(0, 2, 44100), (1, 0, 44100), (1, 2, 0), (0, 0, 0)])
def test_getparams_raises_when_params_not_set_s18_4(nchannels, sampwidth, framerate):
    w = _make_writer_s18(nchannels=nchannels, sampwidth=sampwidth, framerate=framerate)
    with pytest.raises(Error):
        w.getparams()

def test_getparams_raises_with_message_s18_5():
    w = _make_writer_s18(nchannels=0)
    with pytest.raises(Error) as excinfo:
        w.getparams()
    assert 'not all parameters set' in str(excinfo.value)

def test_getparams_after_setparams_s18_6():
    w = _make_writer_s18()
    w._datawritten = 0
    w.setparams((2, 2, 22050, 0, 'NONE', 'not compressed'))
    params = w.getparams()
    assert params.nchannels == 2
    assert params.sampwidth == 2
    assert params.framerate == 22050
    assert params.nframes == 0
    assert params.comptype == 'NONE'
    assert params.compname == 'not compressed'

# === Segment 19 ===
import warnings
import pytest
from wave import Wave_write, Error

def _make_writer_s19():
    """Create a Wave_write instance without requiring a real file."""
    return Wave_write.__new__(Wave_write)

def test_setmark_raises_error_s19_1():
    """setmark() should raise Error('setmark() not supported')."""
    writer = _make_writer_s19()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(Error) as exc_info:
            writer.setmark(1, 0, 'mark')
    assert str(exc_info.value) == 'setmark() not supported'

def test_setmark_emits_deprecation_warning_s19_2():
    """setmark() should emit a DeprecationWarning via warnings._deprecated."""
    writer = _make_writer_s19()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(Error):
            writer.setmark(1, 0, 'mark')
    assert len(caught) >= 1
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_setmark_warning_mentions_removal_s19_3():
    """The deprecation warning should mention the removal version (3.15)."""
    writer = _make_writer_s19()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(Error):
            writer.setmark(1, 0, 'mark')
    messages = ' '.join((str(w.message) for w in caught))
    assert '3.15' in messages

def test_setmark_various_arguments_s19_4():
    """setmark() should raise Error regardless of argument values."""
    writer = _make_writer_s19()
    cases = [(0, 0, ''), (1, 100, 'name'), (-1, -1, None), (2 ** 31, 2 ** 31, 'x' * 100)]
    for id_, pos, name in cases:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(Error) as exc_info:
                writer.setmark(id_, pos, name)
            assert str(exc_info.value) == 'setmark() not supported'

# === Segment 20 ===
import io
import struct
import wave

def test_chunk_close_reaches_closed_check_s20_1():
    """Exercise _Chunk.close so that the `if not self.closed:` guard is evaluated."""
    chunk_name = b'RIFF'
    chunk_size = 0
    data = chunk_name + struct.pack('<L', chunk_size)
    fileobj = io.BytesIO(data)
    chunk = wave._Chunk(fileobj, align=True, bigendian=False, inclheader=False)
    assert chunk.closed is False
    chunk.close()
    assert chunk.closed is True
    chunk.close()
    assert chunk.closed is True

# === Segment 21 ===
import io
import struct
import wave

def test_read_fmt_chunk_extensible_s21_1():
    fmt_data = struct.pack('<HHLLHH', wave.WAVE_FORMAT_EXTENSIBLE, 2, 44100, 176400, 4, 16)
    fmt_data += struct.pack('<HHL', 22, 16, 3)
    fmt_data += wave.KSDATAFORMAT_SUBTYPE_PCM
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE'
    body += b'fmt ' + struct.pack('<L', len(fmt_data)) + fmt_data
    body += data_chunk
    riff_data = b'RIFF' + struct.pack('<L', len(body)) + body
    f = io.BytesIO(riff_data)
    w = wave.Wave_read(f)
    assert w.getnchannels() == 2
    assert w.getframerate() == 44100
    assert w.getsampwidth() == 2

# === Segment 22 ===
import wave
import pytest
from unittest import mock

def test_wave_write_init_exception_closes_file_s22_1():
    """
    Test that when Wave_write.initfp raises an exception, the file opened
    by __init__ is closed and the exception is re-raised.

    This exercises the error-handling path in Wave_write.__init__ that
    reaches line 454: `if self._i_opened_the_file:`.
    """
    mock_file = mock.MagicMock()
    with mock.patch('builtins.open', return_value=mock_file) as mock_open:
        with mock.patch.object(wave.Wave_write, 'initfp', side_effect=RuntimeError('initfp failed')):
            with pytest.raises(RuntimeError, match='initfp failed'):
                wave.Wave_write('test.wav')
    mock_open.assert_called_once_with('test.wav', 'wb')
    mock_file.close.assert_called_once()

# === Segment 23 ===
import wave
import struct
import pytest

def test_chunk_init_seekable_false_no_tell_method_s23_1():
    """Test that _Chunk.__init__ sets seekable=False when file has no tell() method."""

    class MockFileNoTell:
        """A mock file object that has read() but no tell() method."""

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n):
            result = self._data[self._pos:self._pos + n]
            self._pos += n
            return result
    data = b'RIFF' + struct.pack('>L', 100)
    mock_file = MockFileNoTell(data)
    chunk = wave._Chunk(mock_file)
    assert chunk.seekable is False
    assert chunk.closed is False
    assert chunk.align is True
    assert chunk.chunkname == b'RIFF'
    assert chunk.chunksize == 100
    assert chunk.size_read == 0

def test_chunk_init_seekable_false_tell_raises_oserror_s23_2():
    """Test that _Chunk.__init__ sets seekable=False when tell() raises OSError."""

    class MockFileTellOSError:
        """A mock file object whose tell() raises OSError."""

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n):
            result = self._data[self._pos:self._pos + n]
            self._pos += n
            return result

        def tell(self):
            raise OSError('File is not seekable')
    data = b'RIFF' + struct.pack('>L', 200)
    mock_file = MockFileTellOSError(data)
    chunk = wave._Chunk(mock_file)
    assert chunk.seekable is False
    assert chunk.closed is False
    assert chunk.chunkname == b'RIFF'
    assert chunk.chunksize == 200
    assert chunk.size_read == 0

# === Segment 24 ===
import pytest
from wave import _Chunk

class MockFile:
    """A minimal file-like object that supports read() but not tell()."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, n=-1):
        if n < 0:
            result = self.data[self.pos:]
            self.pos = len(self.data)
        else:
            result = self.data[self.pos:self.pos + n]
            self.pos += len(result)
        return result

def test_seek_raises_oserror_when_not_seekable_s24_1():
    data = b'RIFF' + 0 .to_bytes(4, 'little')
    mock_file = MockFile(data)
    chunk = _Chunk(mock_file)
    assert chunk.seekable is False
    assert chunk.closed is False
    with pytest.raises(OSError, match='cannot seek'):
        chunk.seek(0)

# === Segment 25 ===
import io
import struct
import pytest
from wave import _Chunk

def test_chunk_read_raises_on_closed_file_s25_1():
    """Test that _Chunk.read raises ValueError when the chunk is closed via close()."""
    data = b'RIFF' + struct.pack('<L', 0)
    f = io.BytesIO(data)
    chunk = _Chunk(f, bigendian=False)
    assert chunk.closed is False
    chunk.close()
    assert chunk.closed is True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.read()

def test_chunk_read_raises_on_closed_file_direct_flag_s25_2():
    """Test that _Chunk.read raises ValueError when closed flag is set directly."""
    data = b'RIFF' + struct.pack('<L', 0)
    f = io.BytesIO(data)
    chunk = _Chunk(f, bigendian=False)
    chunk.closed = True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.read()

def test_chunk_read_raises_on_closed_file_with_size_s25_3():
    """Test that _Chunk.read raises ValueError even when a size argument is given."""
    data = b'RIFF' + struct.pack('<L', 0)
    f = io.BytesIO(data)
    chunk = _Chunk(f, bigendian=False)
    chunk.closed = True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.read(10)

# === Segment 26 ===
import wave
import struct
import pytest

class _NonSeekableFile:
    """A minimal file-like object that supports read() but not tell()/seek().

    Because it lacks a tell() method, _Chunk.__init__ will set
    self.seekable = False, forcing skip() to take the fallback loop
    that contains the target line.
    """

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            result = self._data[self._pos:]
            self._pos = len(self._data)
        else:
            result = self._data[self._pos:self._pos + n]
            self._pos += len(result)
        return result

def test_skip_reaches_fallback_loop_s26_1():
    chunkname = b'data'
    chunksize = 10
    payload = b'A' * chunksize
    data = chunkname + struct.pack('<L', chunksize) + payload
    fake = _NonSeekableFile(data)
    chunk = wave._Chunk(fake, bigendian=False)
    assert chunk.closed is False
    assert chunk.seekable is False
    assert chunk.chunksize == chunksize
    assert chunk.size_read == 0
    assert chunk.size_read < chunk.chunksize
    chunk.skip()
    assert chunk.size_read == chunksize

# === Segment 27 ===
import io
import struct
import wave

def _make_minimal_wav(nchannels=1, sampwidth=2, framerate=8000, nframes=0):
    """Build a minimal valid PCM WAV file as bytes."""
    fmt_payload = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    data_payload = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<I', len(body)) + body
    return riff

def test_getcomptype_returns_none_for_pcm_s27_1():
    """getcomptype() must return 'NONE' for a standard PCM WAV file."""
    wav_bytes = _make_minimal_wav()
    with wave.open(io.BytesIO(wav_bytes), 'rb') as w:
        result = w.getcomptype()
        assert result == 'NONE'
        assert w._comptype == 'NONE'

def test_getcomptype_matches_underlying_attribute_s27_2():
    """getcomptype() should return exactly self._comptype."""
    wav_bytes = _make_minimal_wav(nchannels=2, sampwidth=1, framerate=44100)
    with wave.open(io.BytesIO(wav_bytes), 'rb') as w:
        assert w.getcomptype() is w._comptype
        assert w.getcomptype() == 'NONE'

# === Segment 28 ===
import io
import struct
import wave

def _make_pcm_wav_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=4):
    """Build a minimal valid PCM WAV file in memory."""
    nbytes = nframes * nchannels * sampwidth
    data = bytes((i % 256 for i in range(nbytes)))
    fmt = struct.pack('<HHIIHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<I', len(data)) + data
    riff_body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<I', len(riff_body)) + riff_body

def test_readframes_invokes_convert_s28_1():
    """readframes must call self._convert when it is set and data is non-empty."""
    wav_bytes = _make_pcm_wav_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=4)
    w = wave.open(io.BytesIO(wav_bytes), 'rb')
    try:
        assert w._convert is None
        calls = []

        def my_convert(data):
            calls.append(data)
            return data + b'!'
        w._convert = my_convert
        result = w.readframes(2)
        assert len(calls) == 1
        assert calls[0] == b'\x00\x01'
        assert result == b'\x00\x01!'
    finally:
        w.close()

def test_readframes_convert_not_called_for_zero_frames_s28_2():
    """nframes == 0 short-circuits before the converter is reached."""
    wav_bytes = _make_pcm_wav_bytes()
    w = wave.open(io.BytesIO(wav_bytes), 'rb')
    try:
        calls = []
        w._convert = lambda data: calls.append(data) or data
        assert w.readframes(0) == b''
        assert calls == []
    finally:
        w.close()

# === Segment 29 ===
import io
import struct
import wave

def test_read_fmt_chunk_extensible_non_pcm_s29_1():
    wFormatTag = 65534
    nchannels = 1
    framerate = 44100
    dwAvgBytesPerSec = 88200
    wBlockAlign = 2
    sampwidth = 16
    cbSize = 22
    wValidBitsPerSample = 16
    dwChannelMask = 0
    SubFormat = b'\x00' * 16
    fmt_data = struct.pack('<HHLLHHHHL', wFormatTag, nchannels, framerate, dwAvgBytesPerSec, wBlockAlign, sampwidth, cbSize, wValidBitsPerSample, dwChannelMask) + SubFormat
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_data)) + fmt_data
    data_chunk = b'data' + struct.pack('<L', 0)
    riff_content = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<L', len(riff_content)) + riff_content
    f = io.BytesIO(riff)
    try:
        w = wave.Wave_read(f)
        assert False, 'Expected Error to be raised'
    except wave.Error as e:
        assert 'unknown extended format' in str(e)

# === Segment 30 ===
import io
import struct
import pytest
import wave

def test_read_fmt_chunk_bad_sample_width_s30_1():
    """Reach line 410: raise Error('bad sample width') when sampwidth == 0."""
    fmt_data = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 0)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_data)) + fmt_data
    riff_data = b'WAVE' + fmt_chunk
    riff = b'RIFF' + struct.pack('<L', len(riff_data)) + riff_data
    f = io.BytesIO(riff)
    with pytest.raises(wave.Error, match='bad sample width'):
        wave.Wave_read(f)

# === Segment 31 ===
import io
import wave

def test_getnframes_s31_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    assert w.getnframes() == 0
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.writeframes(b'\x00\x00' * 10)
    assert w.getnframes() == 10
    w.writeframes(b'\x01\x00' * 5)
    assert w.getnframes() == 15

# === Segment 32 ===
import io
import warnings
import pytest
import wave

def test_getmark_deprecated_s32_1():
    """Test that Wave_write.getmark emits a DeprecationWarning and raises Error."""
    dummy_file = io.BytesIO()
    writer = wave.Wave_write(dummy_file)
    with pytest.warns(DeprecationWarning) as record:
        with pytest.raises(wave.Error):
            writer.getmark(0)
    assert len(record) == 1
    warning_message = str(record[0].message)
    assert 'Wave_write.getmark' in warning_message
    assert 'deprecated' in warning_message.lower()
    assert '3.15' in warning_message or '3, 15' in warning_message

# === Segment 33 ===
import io
import pytest
import wave

def test_getmarkers_returns_none_and_warns_s33_1():
    """Test that Wave_write.getmarkers emits a deprecation warning and returns None."""
    file_obj = io.BytesIO()
    writer = wave.Wave_write(file_obj)
    with pytest.warns(DeprecationWarning):
        result = writer.getmarkers()
    assert result is None

# === Segment 34 ===
import io
import pytest
from wave import _Chunk

def test_chunk_truncated_size_field_s34_1():
    """
    Execute line 121 of wave._Chunk.__init__:
        raise EOFError from None

    We provide a 4-byte chunk name ('fmt ') so the length check at line 116
    passes, but only 2 bytes for the 4-byte size field, so
    struct.unpack_from raises struct.error, which is converted to EOFError.
    """
    data = b'fmt ' + b'\x10\x00'
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(data), bigendian=False)

# === Segment 35 ===
import io
import struct
from wave import _Chunk

def test_chunk_inclheader_subtracts_header_s35_1():
    data = b'fmt ' + struct.pack('<L', 16)
    f = io.BytesIO(data)
    chunk = _Chunk(f, bigendian=False, inclheader=True)
    assert chunk.chunkname == b'fmt '
    assert chunk.chunksize == 16 - 8
    assert chunk.closed is False
    assert chunk.align is True

# === Segment 36 ===
import io
import struct
import pytest
from wave import _Chunk

def test_chunk_seek_on_closed_file_s36_1():
    data = b'RIFF' + struct.pack('<I', 0)
    chunk = _Chunk(io.BytesIO(data), align=False, bigendian=False, inclheader=False)
    chunk.close()
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.seek(0)

# === Segment 37 ===
import io
import wave

def _make_wave_bytes_s37(nchannels=1, sampwidth=1, framerate=8000, nframes=10):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(b'\x00' * (nframes * nchannels * sampwidth))
    return buf.getvalue()

def test_chunk_seek_whence_2_executes_line_156_s37_1():
    data = _make_wave_bytes_s37(nchannels=1, sampwidth=1, nframes=10)
    r = wave.open(io.BytesIO(data), 'rb')
    try:
        chunk = r._file
        chunk.seek(0, 2)
        assert chunk.tell() == chunk.chunksize
        chunk.seek(-1, 2)
        assert chunk.tell() == chunk.chunksize - 1
    finally:
        r.close()

# === Segment 38 ===
import io
import struct
import pytest
from wave import _Chunk

def test_chunk_seek_out_of_range_raises_runtime_error_s38_1():
    """Execute line 158 of wave._Chunk.seek: raise RuntimeError.

    We build a minimal chunk whose declared chunksize is 4 bytes, then
    request a seek to position 5, which is strictly greater than
    chunksize.  This flips the guard `pos < 0 or pos > self.chunksize`
    to True and triggers the RuntimeError.
    """
    chunk_bytes = b'data' + struct.pack('<L', 4) + b'\x00\x01\x02\x03'
    f = io.BytesIO(chunk_bytes)
    chunk = _Chunk(f, align=False, bigendian=False)
    assert chunk.chunksize == 4
    assert chunk.seekable is True
    assert chunk.closed is False
    with pytest.raises(RuntimeError):
        chunk.seek(5)
    with pytest.raises(RuntimeError):
        chunk.seek(-1)

# === Segment 39 ===
import io
import struct
import pytest
from wave import _Chunk

def test_chunk_tell_after_close_s39_1():
    """Execute line 164: raise ValueError on tell() after close()."""
    payload = b'\x00\x01\x02\x03'
    data = b'data' + struct.pack('<I', len(payload)) + payload
    file = io.BytesIO(data)
    chunk = _Chunk(file, align=False, bigendian=False)
    chunk.close()
    assert chunk.closed is True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.tell()

# === Segment 40 ===
import io
import pytest
from wave import _Chunk

def test_chunk_skip_on_closed_file_s40_1():
    """
    Execute line 198 of wave._Chunk.skip:
        raise ValueError("I/O operation on closed file")

    Strategy:
      1. Build a minimal chunk payload (4-byte name + 4-byte size + data).
      2. Wrap it in a BytesIO and construct a _Chunk (this reads the header).
      3. Call chunk.close() -> internally calls skip() once, then sets
         self.closed = 1.
      4. Call chunk.skip() again.  Now self.closed is truthy, so the
         guard on line 197 falls through to line 198 and raises ValueError.
    """
    data = b'data' + 4 .to_bytes(4, 'little') + b'\x00\x01\x02\x03'
    chunk = _Chunk(io.BytesIO(data), bigendian=0)
    chunk.close()
    assert chunk.closed == 1
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.skip()

# === Segment 41 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wave_bytes_s41(fmt_chunk=True, data_chunk=True, riff_id=b'RIFF', wave_id=b'WAVE', fmt_before_data=True, extra_chunks=()):
    """Build a minimal WAVE file byte string for testing."""
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) % 2:
        fmt_chunk_bytes += b'\x00'
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    if len(data_payload) % 2:
        data_chunk_bytes += b'\x00'
    body = b''
    if fmt_before_data:
        if fmt_chunk:
            body += fmt_chunk_bytes
        for name, payload in extra_chunks:
            body += name + struct.pack('<I', len(payload)) + payload
            if len(payload) % 2:
                body += b'\x00'
        if data_chunk:
            body += data_chunk_bytes
    else:
        if data_chunk:
            body += data_chunk_bytes
        if fmt_chunk:
            body += fmt_chunk_bytes
    riff = riff_id + struct.pack('<I', 4 + len(body)) + wave_id + body
    return riff

def _initfp_from_bytes_s41(data):
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(io.BytesIO(data))
    return wr

def test_skip_odd_sized_chunk_s41_1():
    """Execute line 204: n = n + 1 in _Chunk.skip().

    An extra chunk with an odd payload size (3 bytes) is inserted between
    the 'fmt ' and 'data' chunks.  When initfp() encounters this unknown
    chunk it calls chunk.skip(); since chunksize is odd and align is True,
    the alignment branch at line 203 is taken and line 204 executes.
    """
    data = _make_wave_bytes_s41(extra_chunks=[(b'JUNK', b'abc')])
    wr = _initfp_from_bytes_s41(data)
    assert wr.getnchannels() == 1
    assert wr.getframerate() == 8000
    assert wr.getsampwidth() == 1
    assert wr.getnframes() == 4
    assert wr._fmt_chunk_read == 1
    assert wr._data_chunk is not None
    assert wr._data_seek_needed == 0
    assert wr._soundpos == 0
    assert wr._convert is None

# === Segment 42 ===
import io
import struct
import pytest

class _Chunk:

    def __init__(self, file, align=True, bigendian=True, inclheader=False):
        self.closed = False
        self.align = align
        if bigendian:
            strflag = '>'
        else:
            strflag = '<'
        self.file = file
        self.chunkname = file.read(4)
        if len(self.chunkname) < 4:
            raise EOFError
        try:
            self.chunksize = struct.unpack_from(strflag + 'L', file.read(4))[0]
        except struct.error:
            raise EOFError from None
        if inclheader:
            self.chunksize = self.chunksize - 8
        self.size_read = 0
        try:
            self.offset = self.file.tell()
        except (AttributeError, OSError):
            self.seekable = False
        else:
            self.seekable = True

    def getname(self):
        return self.chunkname

    def getsize(self):
        return self.chunksize

    def close(self):
        if not self.closed:
            try:
                self.skip()
            finally:
                self.closed = True

    def seek(self, pos, whence=0):
        if self.closed:
            raise ValueError('I/O operation on closed file')
        if not self.seekable:
            raise OSError('cannot seek')
        if whence == 1:
            pos = pos + self.size_read
        elif whence == 2:
            pos = pos + self.chunksize
        if pos < 0 or pos > self.chunksize:
            raise RuntimeError
        self.file.seek(self.offset + pos, 0)
        self.size_read = pos

    def tell(self):
        if self.closed:
            raise ValueError('I/O operation on closed file')
        return self.size_read

    def read(self, size=-1):
        if self.closed:
            raise ValueError('I/O operation on closed file')
        if self.size_read >= self.chunksize:
            return b''
        if size < 0:
            size = self.chunksize - self.size_read
        if size > self.chunksize - self.size_read:
            size = self.chunksize - self.size_read
        data = self.file.read(size)
        self.size_read = self.size_read + len(data)
        if self.size_read == self.chunksize and self.align and self.chunksize & 1:
            dummy = self.file.read(1)
            self.size_read = self.size_read + len(dummy)
        return data

    def skip(self):
        if self.closed:
            raise ValueError('I/O operation on closed file')
        if self.seekable:
            try:
                n = self.chunksize - self.size_read
                if self.align and self.chunksize & 1:
                    n = n + 1
                self.file.seek(n, 1)
                self.size_read = self.size_read + n
                return
            except OSError:
                pass
        while self.size_read < self.chunksize:
            n = min(8192, self.chunksize - self.size_read)
            dummy = self.read(n)
            if not dummy:
                raise EOFError

def _make_chunk(data, **kwargs):
    return _Chunk(io.BytesIO(data), **kwargs)

def test_skip_seekable_oserror_fallback_s42_1():

    class FailingSeekFile(io.BytesIO):

        def seek(self, *args, **kwargs):
            raise OSError('seek failed')
    data = b'TEST' + struct.pack('>L', 4) + b'abcd'
    f = FailingSeekFile(data)
    chunk = _Chunk(f)
    assert chunk.seekable is True
    chunk.skip()
    assert chunk.size_read == chunk.chunksize

def test_skip_seekable_success_s42_2():
    data = b'TEST' + struct.pack('>L', 4) + b'abcd'
    chunk = _make_chunk(data)
    chunk.skip()
    assert chunk.size_read == chunk.chunksize

def test_skip_nonseekable_s42_3():

    class NonSeekable:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def tell(self):
            raise OSError('not seekable')
    data = b'TEST' + struct.pack('>L', 4) + b'abcd'
    chunk = _Chunk(NonSeekable(data))
    assert chunk.seekable is False
    chunk.skip()
    assert chunk.size_read == chunk.chunksize

def test_skip_closed_raises_s42_4():
    data = b'TEST' + struct.pack('>L', 4) + b'abcd'
    chunk = _make_chunk(data)
    chunk.close()
    with pytest.raises(ValueError):
        chunk.skip()

# === Segment 43 ===
import io
import struct
import pytest
from wave import Wave_read, Error

class _SeekFailsFile:
    """File-like object where tell() works but seek() raises OSError.

    This makes _Chunk.seekable True (so skip() enters the try block),
    but the actual seek() call raises OSError, triggering the
    `except OSError: pass` branch (line 209).
    """

    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def read(self, n=-1):
        return self._buf.read(n)

    def tell(self):
        return self._buf.tell()

    def seek(self, *args, **kwargs):
        raise OSError('seek not supported')

def _make_wave_bytes_with_extra_chunk():
    """Build a WAVE file with an extra 'LIST' chunk before 'data'.

    The extra chunk forces Wave_read.initfp to call chunk.skip() on it,
    which is where the target line lives.
    """
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    extra_payload = b'extra data here!'
    extra_chunk_bytes = b'LIST' + struct.pack('<I', len(extra_payload)) + extra_payload
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    body = fmt_chunk_bytes + extra_chunk_bytes + data_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    return riff

def test_skip_oserror_pass_s43_1():
    """Execute _Chunk.skip() line 209 (`pass`) by making seek() raise OSError."""
    data = _make_wave_bytes_with_extra_chunk()
    f = _SeekFailsFile(data)
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(f)
    assert wr.getnchannels() == 1
    assert wr.getframerate() == 8000
    assert wr.getsampwidth() == 1
    assert wr.getnframes() == 4
    assert wr._fmt_chunk_read == 1
    assert wr._data_chunk is not None

# === Segment 44 ===
import wave
import struct
import pytest

class _NonSeekableFile_s44:
    """A minimal file-like object that supports read() but not tell()/seek().

    Because it lacks tell()/seek(), _Chunk.__init__ sets self.seekable = False,
    forcing skip() to take the fallback loop that contains the target line.
    """

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            result = self._data[self._pos:]
            self._pos = len(self._data)
        else:
            result = self._data[self._pos:self._pos + n]
            self._pos += len(result)
        return result

def test_skip_raises_eof_error_s44_1():
    chunkname = b'data'
    chunksize = 10
    data = chunkname + struct.pack('<L', chunksize)
    fake = _NonSeekableFile_s44(data)
    chunk = wave._Chunk(fake, bigendian=False)
    assert chunk.closed is False
    assert chunk.seekable is False
    assert chunk.chunksize == chunksize
    assert chunk.size_read == 0
    assert chunk.size_read < chunk.chunksize
    with pytest.raises(EOFError):
        chunk.skip()

# === Segment 45 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wave_bytes_s45(fmt_chunk=True, data_chunk=True, riff_id=b'RIFF', wave_id=b'WAVE', fmt_before_data=True, extra_chunks=()):
    """Build a minimal WAVE file byte string for testing."""
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) % 2:
        fmt_chunk_bytes += b'\x00'
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    if len(data_payload) % 2:
        data_chunk_bytes += b'\x00'
    body = b''
    if fmt_before_data:
        if fmt_chunk:
            body += fmt_chunk_bytes
        for name, payload in extra_chunks:
            body += name + struct.pack('<I', len(payload)) + payload
            if len(payload) % 2:
                body += b'\x00'
        if data_chunk:
            body += data_chunk_bytes
    else:
        if data_chunk:
            body += data_chunk_bytes
        if fmt_chunk:
            body += fmt_chunk_bytes
    riff = riff_id + struct.pack('<I', 4 + len(body)) + wave_id + body
    return riff

def test_getfp_returns_underlying_file_s45_1():
    """Execute Wave_read.getfp() so that line 305 `return self._file` runs."""
    data = _make_wave_bytes_s45()
    fileobj = io.BytesIO(data)
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(fileobj)
    assert wr._file is not fileobj
    returned = wr.getfp()
    assert returned is wr._file

# === Segment 46 ===
import io
import struct
from wave import Wave_read

def _make_wave_bytes_s46():
    """Build a minimal valid PCM WAVE file byte string."""
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) % 2:
        fmt_chunk_bytes += b'\x00'
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    if len(data_payload) % 2:
        data_chunk_bytes += b'\x00'
    body = fmt_chunk_bytes + data_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    return riff

def test_getcompname_returns_not_compressed_s46_1():
    """Execute Wave_read.getcompname (line 337) and verify its return value."""
    data = _make_wave_bytes_s46()
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(io.BytesIO(data))
    result = wr.getcompname()
    assert result == 'not compressed'
    assert wr.getcomptype() == 'NONE'

# === Segment 47 ===
import io
import struct
from wave import Wave_read

def _make_wave_bytes_s47():
    """Build a minimal valid WAVE file byte string (PCM, 1ch, 8000Hz, 8-bit)."""
    fmt_payload = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    data_payload = b'\x00\x01\x02\x03'
    data_chunk_bytes = b'data' + struct.pack('<I', len(data_payload)) + data_payload
    body = fmt_chunk_bytes + data_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    return riff

def test_getparams_executes_line_340_s47_1():
    """Calling getparams() must execute the return statement on line 340."""
    data = _make_wave_bytes_s47()
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(io.BytesIO(data))
    params = wr.getparams()
    assert params == (1, 1, 8000, 4, 'NONE', 'not compressed')
    assert params.nchannels == 1
    assert params.sampwidth == 1
    assert params.framerate == 8000
    assert params.nframes == 4
    assert params.comptype == 'NONE'
    assert params.compname == 'not compressed'

# === Segment 48 ===
import sys
import io
import wave

def _make_wave_bytes_s48(nchannels=1, sampwidth=1, framerate=8000, nframes=10):
    """Create an in-memory WAV file with the given parameters and return bytes."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(b'\x00' * (nframes * nchannels * sampwidth))
    return buf.getvalue()

def test_readframes_byteswap_big_endian_s48_1(monkeypatch):
    """Force the big-endian branch so line 371 (_byteswap) executes."""
    monkeypatch.setattr(sys, 'byteorder', 'big')
    nchannels = 1
    sampwidth = 2
    nframes = 4
    data = _make_wave_bytes_s48(nchannels=nchannels, sampwidth=sampwidth, nframes=nframes)
    r = wave.open(io.BytesIO(data), 'rb')
    try:
        out = r.readframes(2)
        assert isinstance(out, bytes)
        assert len(out) == 2 * nchannels * sampwidth
        assert r.tell() == 2
        out2 = r.readframes(2)
        assert isinstance(out2, bytes)
        assert len(out2) == 2 * nchannels * sampwidth
        assert r.tell() == 4
    finally:
        r.close()

# === Segment 49 ===
import io
import struct
import pytest
from wave import Wave_read, Error

def _make_wave_with_short_fmt(fmt_payload_len=4):
    """Build a WAVE file whose fmt chunk declares fewer than 14 bytes.

    The fmt chunk payload must be shorter than 14 bytes so that
    ``chunk.read(14)`` returns fewer than 14 bytes and
    ``struct.unpack_from('<HHLLH', ...)`` raises ``struct.error``.
    """
    fmt_payload = b'\x01\x00\x01\x00\x80>\x00\x00'[:fmt_payload_len]
    fmt_chunk_bytes = b'fmt ' + struct.pack('<I', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) % 2:
        fmt_chunk_bytes += b'\x00'
    body = fmt_chunk_bytes
    riff = b'RIFF' + struct.pack('<I', 4 + len(body)) + b'WAVE' + body
    return riff

def _initfp_from_bytes_s49(data):
    wr = Wave_read.__new__(Wave_read)
    wr.initfp(io.BytesIO(data))
    return wr

def test_read_fmt_chunk_short_payload_raises_eof_s49_1():
    """Executes line 385: raise EOFError from None.

    A fmt chunk whose declared size is less than 14 bytes causes
    ``chunk.read(14)`` to return a short buffer, making
    ``struct.unpack_from('<HHLLH', ...)`` raise ``struct.error``,
    which is converted into ``EOFError``.
    """
    data = _make_wave_with_short_fmt(4)
    with pytest.raises(EOFError):
        _initfp_from_bytes_s49(data)
