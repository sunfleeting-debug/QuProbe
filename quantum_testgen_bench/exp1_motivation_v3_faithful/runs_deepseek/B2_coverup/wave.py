# === Segment 0 ===
import io
import struct
import pytest
import wave

def _make_wav(chunks, riff=b'RIFF', wave_id=b'WAVE'):
    """Build a WAV byte stream from a list of (name, payload) chunks.

    Odd-sized chunk payloads are padded with a zero byte, as required by
    the RIFF/WAVE format.
    """
    body = wave_id
    for name, payload in chunks:
        body += name + struct.pack('<L', len(payload)) + payload
        if len(payload) & 1:
            body += b'\x00'
    return riff + struct.pack('<L', len(body)) + body

def _fmt_payload(nchannels=1, framerate=8000, sampwidth=2):
    block_align = nchannels * sampwidth
    avg = framerate * block_align
    return struct.pack('<HHLLHH', 1, nchannels, framerate, avg, block_align, sampwidth * 8)

def test_initfp_happy_path_fmt_then_data_s0_1():
    """Covers the normal path: fmt chunk then data chunk (lines 248-277)."""
    fmt = _fmt_payload()
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'fmt ', fmt), (b'data', data)])
    w = wave.Wave_read(io.BytesIO(raw))
    try:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getnframes() == len(data) // 2
        assert w._fmt_chunk_read == 1
        assert w._data_chunk is not None
        assert w._data_seek_needed == 0
    finally:
        w.close()

def test_initfp_skips_unknown_chunk_before_data_s0_2():
    """Covers the chunk.skip() branch (line 275) for an unknown chunk."""
    fmt = _fmt_payload()
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'JUNK', b'abcdefgh'), (b'fmt ', fmt), (b'data', data)])
    w = wave.Wave_read(io.BytesIO(raw))
    try:
        assert w._fmt_chunk_read == 1
        assert w._data_chunk is not None
        assert w.getnframes() == len(data) // 2
    finally:
        w.close()

def test_initfp_eof_break_when_no_data_chunk_s0_3():
    """Covers the EOFError break (lines 262-263) and missing-data error (276-277)."""
    fmt = _fmt_payload()
    raw = _make_wav([(b'fmt ', fmt)])
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(raw))

def test_initfp_missing_fmt_chunk_s0_4():
    """Covers the 'fmt chunk and/or data chunk missing' error (lines 276-277)."""
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'data', data)])
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(raw))

def test_initfp_data_before_fmt_raises_s0_5():
    """Covers the 'data chunk before fmt chunk' error (lines 269-270)."""
    data = b'\x00\x01\x02\x03'
    fmt = _fmt_payload()
    raw = _make_wav([(b'data', data), (b'fmt ', fmt)])
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(raw))

def test_initfp_bad_riff_id_s0_6():
    """Covers the 'file does not start with RIFF id' error (lines 252-253)."""
    fmt = _fmt_payload()
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'fmt ', fmt), (b'data', data)], riff=b'RIFX')
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(raw))

def test_initfp_not_wave_file_s0_7():
    """Covers the 'not a WAVE file' error (lines 254-255)."""
    fmt = _fmt_payload()
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'fmt ', fmt), (b'data', data)], wave_id=b'AVI ')
    with pytest.raises(wave.Error):
        wave.Wave_read(io.BytesIO(raw))

def test_initfp_unknown_chunk_after_fmt_before_data_s0_8():
    """Covers skip() after fmt chunk is read, then data found (line 275)."""
    fmt = _fmt_payload()
    data = b'\x00\x01\x02\x03'
    raw = _make_wav([(b'fmt ', fmt), (b'LIST', b'xyz'), (b'data', data)])
    w = wave.Wave_read(io.BytesIO(raw))
    try:
        assert w._fmt_chunk_read == 1
        assert w._data_chunk is not None
        assert w.getnframes() == len(data) // 2
    finally:
        w.close()

# === Segment 1 ===
import io
import sys
import wave

def _make_wav_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4):
    """Create an in-memory WAV file and return its bytes."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.setnframes(nframes)
        w.writeframes(b'\x00' * (nframes * nchannels * sampwidth))
    return buf.getvalue()

def test_readframes_seek_needed_with_pos_s1_1():
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=4)
    with wave.open(io.BytesIO(data), 'rb') as r:
        r.setpos(2)
        assert r._data_seek_needed == 1
        out = r.readframes(1)
        assert r._data_seek_needed == 0
        assert r.tell() == 3
        assert len(out) == 1 * 2

def test_readframes_seek_needed_without_pos_s1_2():
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=4)
    with wave.open(io.BytesIO(data), 'rb') as r:
        r.rewind()
        assert r._data_seek_needed == 1
        out = r.readframes(2)
        assert r._data_seek_needed == 0
        assert r.tell() == 2
        assert len(out) == 2 * 2

def test_readframes_zero_frames_s1_3():
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=4)
    with wave.open(io.BytesIO(data), 'rb') as r:
        out = r.readframes(0)
        assert out == b''
        assert r.tell() == 0

def test_readframes_byteswap_bigendian_s1_4(monkeypatch):
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    monkeypatch.setattr(sys, 'byteorder', 'big')
    with wave.open(io.BytesIO(data), 'rb') as r:
        out = r.readframes(2)
        assert len(out) == 2 * 2
        assert r.tell() == 2

def test_readframes_convert_applied_s1_5():
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    with wave.open(io.BytesIO(data), 'rb') as r:
        calls = []

        def conv(d):
            calls.append(d)
            return d + b'\xff'
        r._convert = conv
        out = r.readframes(2)
        assert calls, 'convert should have been called'
        assert out.endswith(b'\xff')
        assert r.tell() == (2 * 2 + 1) // (1 * 2)

def test_readframes_convert_not_called_on_empty_s1_6():
    data = _make_wav_bytes(nchannels=1, sampwidth=2, nframes=2)
    with wave.open(io.BytesIO(data), 'rb') as r:
        calls = []

        def conv(d):
            calls.append(d)
            return d
        r._convert = conv
        r.setpos(2)
        out = r.readframes(5)
        assert out == b''
        assert calls == []
        assert r.tell() == 2

# === Segment 2 ===
import wave
import os
import tempfile

def test_close_patches_header_and_closes_opened_file_s2_1(tmp_path):
    path = str(tmp_path / 'test.wav')
    w = wave.Wave_write(path)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(100)
    w.writeframesraw(b'\x00\x00' * 10)
    assert w._datalength != w._datawritten
    w.close()
    assert w._i_opened_the_file is None
    assert w._file is None
    with wave.open(path, 'rb') as r:
        assert r.getnframes() == 10
        assert r.getnchannels() == 1
        assert r.getsampwidth() == 2
        assert r.getframerate() == 8000
        assert r.readframes(10) == b'\x00\x00' * 10

# === Segment 3 ===
import sys
import wave
import pytest

def test_writeframesraw_memoryview_and_convert_and_byteswap_s3_1(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'byteorder', 'big')
    path = tmp_path / 'test.wav'
    w = wave.open(str(path), 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        calls = []

        def converter(data):
            calls.append(data)
            return data
        w._convert = converter
        data = memoryview(bytearray(b'\x01\x02\x03\x04'))
        w.writeframesraw(data)
        assert len(calls) == 1
        assert w._datawritten == 4
        assert w._nframeswritten == 2
    finally:
        w.close()
    with wave.open(str(path), 'rb') as r:
        assert r.getnchannels() == 1
        assert r.getsampwidth() == 2
        assert r.getframerate() == 44100
        assert r.readframes(2) == b'\x01\x02\x03\x04'

# === Segment 4 ===
import wave
import pytest

def _make_wav_file(tmp_path):
    """Create a minimal valid wav file and return its path."""
    path = tmp_path / 'test.wav'
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 10)
    return str(path)

def test_open_mode_none_with_mode_attr_s4_1(tmp_path):
    """Cover lines 656-657: mode is None and f has a 'mode' attribute."""
    path = _make_wav_file(tmp_path)
    f = open(path, 'rb')
    try:
        assert f.mode == 'rb'
        reader = wave.open(f)
        try:
            assert isinstance(reader, wave.Wave_read)
            assert reader.getnchannels() == 1
        finally:
            reader.close()
    finally:
        f.close()

def test_open_mode_none_without_mode_attr_s4_2(tmp_path):
    """Cover line 659: mode is None and f has no 'mode' attribute -> 'rb'."""
    path = _make_wav_file(tmp_path)

    class NoModeFile:

        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            if name == 'mode':
                raise AttributeError(name)
            return getattr(self._real, name)
    real = open(path, 'rb')
    wrapper = NoModeFile(real)
    try:
        assert not hasattr(wrapper, 'mode')
        reader = wave.open(wrapper)
        try:
            assert isinstance(reader, wave.Wave_read)
            assert reader.getnchannels() == 1
        finally:
            reader.close()
    finally:
        real.close()

def test_open_invalid_mode_raises_error_s4_3(tmp_path):
    """Cover line 665: invalid mode raises wave.Error."""
    path = _make_wav_file(tmp_path)
    f = open(path, 'rb')
    try:
        with pytest.raises(wave.Error):
            wave.open(f, 'x')
    finally:
        f.close()

# === Segment 5 ===
import builtins
import pytest
import wave

def test_wave_read_initfp_raises_closes_opened_file_s5_1(tmp_path, monkeypatch):
    p = tmp_path / 'not_a_wave.wav'
    p.write_bytes(b'this is not a valid wave file')
    opened_files = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        opened_files.append(f)
        return f
    monkeypatch.setattr(builtins, 'open', tracking_open)
    with pytest.raises(Exception):
        wave.Wave_read(str(p))
    assert len(opened_files) == 1
    assert opened_files[0].closed is True

def test_wave_read_initfp_raises_without_opened_file_s5_2(tmp_path, monkeypatch):
    p = tmp_path / 'not_a_wave2.wav'
    p.write_bytes(b'still not a valid wave file')
    f = open(str(p), 'rb')
    try:
        with pytest.raises(Exception):
            wave.Wave_read(f)
        assert f.closed is False
    finally:
        f.close()

# === Segment 6 ===
import builtins
import pytest
import wave

def test_wave_write_initfp_raises_closes_opened_file_s6_1(tmp_path, monkeypatch):
    path = tmp_path / 'test.wav'
    path.write_bytes(b'')
    opened = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        opened.append(f)
        return f
    monkeypatch.setattr(builtins, 'open', tracking_open)

    def bad_initfp(self, f):
        raise ValueError('boom')
    monkeypatch.setattr(wave.Wave_write, 'initfp', bad_initfp)
    with pytest.raises(ValueError, match='boom'):
        wave.Wave_write(str(path))
    assert len(opened) == 1
    assert opened[0].closed

def test_wave_write_initfp_raises_no_opened_file_s6_2(monkeypatch):

    def bad_initfp(self, f):
        raise ValueError('boom')
    monkeypatch.setattr(wave.Wave_write, 'initfp', bad_initfp)
    with pytest.raises(ValueError, match='boom'):
        wave.Wave_write(object())

# === Segment 7 ===
import wave
import pytest

def test_setcomptype_after_datawritten_raises_s7_1():
    w = wave.Wave_write(None)
    w._datawritten = 1
    with pytest.raises(wave.Error):
        w.setcomptype('NONE', 'not compressed')

def test_setcomptype_unsupported_raises_s7_2():
    w = wave.Wave_write(None)
    w._datawritten = 0
    with pytest.raises(wave.Error):
        w.setcomptype('ULAW', 'u-law')

def test_setcomptype_success_sets_attributes_s7_3():
    w = wave.Wave_write(None)
    w._datawritten = 0
    w.setcomptype('NONE', 'not compressed')
    assert w._comptype == 'NONE'
    assert w._compname == 'not compressed'

# === Segment 8 ===
import io
import wave
import pytest

def test_setparams_sets_all_parameters_s8_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
        assert w.getnchannels() == 2
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        assert w.getnframes() == 0
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'
    finally:
        w.close()

def test_setparams_raises_after_data_written_s8_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
        w.writeframes(b'\x00')
        assert w._datawritten
        with pytest.raises(wave.Error):
            w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    finally:
        w.close()

# === Segment 9 ===
import io
import wave
import pytest

def test_setnchannels_after_datawritten_raises_s9_1():
    f = io.BytesIO()
    w = wave.Wave_write(f)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.writeframes(b'\x00\x00')
    assert w._datawritten > 0
    with pytest.raises(wave.Error):
        w.setnchannels(2)

def test_setnchannels_bad_number_raises_s9_2():
    f = io.BytesIO()
    w = wave.Wave_write(f)
    assert w._datawritten == 0
    with pytest.raises(wave.Error):
        w.setnchannels(0)
    with pytest.raises(wave.Error):
        w.setnchannels(-1)

# === Segment 10 ===
import io
import wave
import pytest

def test_setsampwidth_after_data_written_s10_1():
    w = wave.Wave_write(io.BytesIO())
    w._datawritten = 1
    with pytest.raises(wave.Error):
        w.setsampwidth(2)

def test_setsampwidth_bad_sample_width_s10_2():
    w = wave.Wave_write(io.BytesIO())
    w._datawritten = 0
    with pytest.raises(wave.Error):
        w.setsampwidth(0)
    with pytest.raises(wave.Error):
        w.setsampwidth(5)
    assert w._sampwidth == 0

# === Segment 11 ===
import wave
import io
import pytest

def test_setframerate_after_datawritten_raises_s11_1():
    w = wave.Wave_write(io.BytesIO())
    w._datawritten = 1
    with pytest.raises(wave.Error):
        w.setframerate(44100)

def test_setframerate_bad_frame_rate_raises_s11_2():
    w = wave.Wave_write(io.BytesIO())
    w._datawritten = 0
    with pytest.raises(wave.Error):
        w.setframerate(0)

# === Segment 12 ===
import wave
import pytest

def test_setpos_out_of_range_raises_error_s12_1(monkeypatch):
    reader = wave.Wave_read.__new__(wave.Wave_read)
    reader._nframes = 10
    reader._soundpos = 0
    reader._data_seek_needed = 0
    with pytest.raises(wave.Error):
        reader.setpos(-1)
    with pytest.raises(wave.Error):
        reader.setpos(11)
    assert reader._soundpos == 0
    assert reader._data_seek_needed == 0

def test_setpos_in_range_updates_state_s12_2():
    reader = wave.Wave_read.__new__(wave.Wave_read)
    reader._nframes = 10
    reader._soundpos = 0
    reader._data_seek_needed = 0
    reader.setpos(5)
    assert reader._soundpos == 5
    assert reader._data_seek_needed == 1

# === Segment 13 ===
import io
import wave
import pytest

def test_getnchannels_raises_when_not_set_s13_1():
    f = io.BytesIO()
    w = wave.Wave_write(f)
    assert w._nchannels == 0
    with pytest.raises(wave.Error, match='number of channels not set'):
        w.getnchannels()

def test_getnchannels_returns_set_value_s13_2():
    f = io.BytesIO()
    w = wave.Wave_write(f)
    w.setnchannels(2)
    assert w.getnchannels() == 2

# === Segment 14 ===
import wave
import pytest

def test_getsampwidth_raises_when_not_set_s14_1(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._sampwidth = 0
    with pytest.raises(wave.Error, match='sample width not set'):
        w.getsampwidth()
    assert w._sampwidth == 0

def test_getsampwidth_returns_value_when_set_s14_2():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._sampwidth = 2
    assert w.getsampwidth() == 2

# === Segment 15 ===
import wave
import pytest

def test_getframerate_raises_when_not_set_s15_1():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._framerate = 0
    with pytest.raises(wave.Error):
        w.getframerate()

def test_getframerate_returns_when_set_s15_2():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._framerate = 44100
    assert w.getframerate() == 44100

# === Segment 16 ===
import wave
import pytest

def test_setnframes_after_datawritten_raises_s16_1(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._datawritten = 1
    w._nframes = 0
    with pytest.raises(wave.Error):
        w.setnframes(10)
    assert w._nframes == 0

# === Segment 17 ===
import wave
import pytest

def test_getparams_raises_when_params_not_set_s17_1():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._nchannels = 0
    w._sampwidth = 0
    w._framerate = 0
    w._nframes = 0
    w._comptype = 'NONE'
    w._compname = 'not compressed'
    with pytest.raises(wave.Error, match='not all parameters set'):
        w.getparams()

def test_getparams_raises_when_only_some_params_set_s17_2():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._nchannels = 1
    w._sampwidth = 0
    w._framerate = 44100
    w._nframes = 0
    w._comptype = 'NONE'
    w._compname = 'not compressed'
    with pytest.raises(wave.Error, match='not all parameters set'):
        w.getparams()

def test_getparams_returns_params_when_all_set_s17_3():
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._nchannels = 2
    w._sampwidth = 2
    w._framerate = 44100
    w._nframes = 100
    w._comptype = 'NONE'
    w._compname = 'not compressed'
    params = w.getparams()
    assert params == (2, 2, 44100, 100, 'NONE', 'not compressed')

# === Segment 18 ===
import io
import wave

def test_writeframes_patches_header_when_datalength_differs_s18_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(100)
    data = b'\x00' * 10
    w.writeframes(data)
    assert w._datalength == w._datawritten == 10
    raw = buf.getvalue()
    assert raw[4:8] == (36 + 10).to_bytes(4, 'little')
    assert raw[40:44] == 10 .to_bytes(4, 'little')
    w.close()

def test_writeframes_no_patch_when_datalength_matches_s18_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(10)
    data = b'\x00' * 10
    w.writeframes(data)
    assert w._datalength == w._datawritten == 10
    w.close()

# === Segment 19 ===
import wave
import warnings
import pytest

def test_getmarkers_deprecated_s19_1(monkeypatch):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = wave.Wave_read.getmarkers(object())
    assert result is None
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert 'Wave_read.getmarkers' in str(caught[0].message)

# === Segment 20 ===
import wave
import warnings
import pytest

def test_getmark_deprecated_and_raises_s20_1(monkeypatch):
    w = wave.Wave_read.__new__(wave.Wave_read)
    calls = []

    def fake_deprecated(name, remove=None):
        calls.append((name, remove))
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    with pytest.raises(wave.Error):
        w.getmark(0)
    assert calls == [('Wave_read.getmark', (3, 15))]

# === Segment 21 ===
import wave
import warnings
import pytest

def test_setmark_deprecated_and_raises_s21_1(monkeypatch):
    writer = wave.Wave_write.__new__(wave.Wave_write)
    recorded = {}

    def fake_deprecated(name, remove=None):
        recorded['name'] = name
        recorded['remove'] = remove
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    with pytest.raises(wave.Error) as excinfo:
        writer.setmark(1, 0, 'name')
    assert recorded['name'] == 'Wave_write.setmark'
    assert recorded['remove'] == (3, 15)
    assert 'setmark() not supported' in str(excinfo.value)

# === Segment 22 ===
import wave
import warnings
import pytest

def test_getmark_deprecated_and_raises_s22_1(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    calls = []

    def fake_deprecated(name, remove=None):
        calls.append((name, remove))
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    with pytest.raises(wave.Error):
        w.getmark(1)
    assert calls == [('Wave_write.getmark', (3, 15))]

# === Segment 23 ===
import wave
import warnings
import pytest

def test_getmarkers_deprecated_s23_1(monkeypatch):
    writer = wave.Wave_write.__new__(wave.Wave_write)
    recorded = {}

    def fake_deprecated(name, remove=None, **kwargs):
        recorded['name'] = name
        recorded['remove'] = remove
    monkeypatch.setattr(warnings, '_deprecated', fake_deprecated)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = writer.getmarkers()
    assert result is None
    assert recorded['name'] == 'Wave_write.getmarkers'
    assert recorded['remove'] == (3, 15)

# === Segment 24 ===
import wave
import io

def test_getfp_returns_underlying_file_s24_1():
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b'\x00\x00' * 10)
    buf.seek(0)
    reader = wave.open(buf, 'rb')
    try:
        fp = reader.getfp()
        assert fp is reader._file
        assert fp.file is buf
    finally:
        reader.close()

# === Segment 25 ===
import io
import struct
import wave
import pytest

def _make_wav_bytes_s25(nchannels=1, sampwidth=2, framerate=8000, nframes=0):
    """Build a minimal valid PCM WAV file in memory."""
    data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_chunk = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * nchannels * sampwidth, nchannels * sampwidth, sampwidth * 8)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data))
    out = io.BytesIO()
    out.write(b'RIFF')
    out.write(struct.pack('<L', riff_size))
    out.write(b'WAVE')
    out.write(b'fmt ')
    out.write(struct.pack('<L', len(fmt_chunk)))
    out.write(fmt_chunk)
    out.write(b'data')
    out.write(struct.pack('<L', len(data)))
    out.write(data)
    out.seek(0)
    return out

def test_getcomptype_returns_none_for_pcm_s25_1():
    """Line 334: getcomptype() must return the stored compression type."""
    buf = _make_wav_bytes_s25()
    reader = wave.open(buf, 'rb')
    try:
        assert reader.getcomptype() == 'NONE'
        params = reader.getparams()
        assert params.comptype == 'NONE'
        assert params.compname == 'not compressed'
    finally:
        reader.close()

def test_getcomptype_after_close_uses_stored_value_s25_2():
    """getcomptype() reads the cached attribute, independent of the file."""
    buf = _make_wav_bytes_s25(nchannels=2, sampwidth=1, framerate=44100, nframes=4)
    reader = wave.open(buf, 'rb')
    try:
        assert reader.getcomptype() == 'NONE'
    finally:
        reader.close()
    assert reader.getcomptype() == 'NONE'

# === Segment 26 ===
import io
import wave

def test_tell_returns_nframeswritten_s26_1():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.setnframes(0)
        w.setcomptype('NONE', 'not compressed')
        assert w.tell() == 0
        w.writeframes(b'\x00\x00' * 4)
        assert w.tell() == 4
        assert w.tell() == w._nframeswritten
    finally:
        w.close()

def test_tell_after_multiple_writes_s26_2():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    try:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.setnframes(0)
        w.setcomptype('NONE', 'not compressed')
        assert w.tell() == 0
        w.writeframes(b'\x00\x00\x00\x00' * 2)
        assert w.tell() == 2
        w.writeframes(b'\x00\x00\x00\x00' * 3)
        assert w.tell() == 5
        assert w.tell() == w._nframeswritten
    finally:
        w.close()

# === Segment 27 ===
import struct
import pytest
import wave

def _make_chunk(data):

    class _Chunk:

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n):
            result = self._data[self._pos:self._pos + n]
            self._pos += n
            return result
    return _Chunk(data)

def _make_reader():
    reader = wave.Wave_read.__new__(wave.Wave_read)
    return reader

def test_read_fmt_chunk_struct_error_on_header_s27_1():
    reader = _make_reader()
    chunk = _make_chunk(b'\x01\x00')
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_unknown_format_s27_2():
    reader = _make_reader()
    data = struct.pack('<HHLLH', 39321, 1, 8000, 16000, 2)
    chunk = _make_chunk(data)
    with pytest.raises(wave.Error):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_struct_error_on_sampwidth_s27_3():
    reader = _make_reader()
    data = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    chunk = _make_chunk(data)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_unknown_subformat_s27_4():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 0)
    subformat = b'\x00' * 16
    chunk = _make_chunk(header + sampwidth + ext + subformat)
    with pytest.raises(wave.Error):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_short_subformat_s27_5():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 0)
    subformat = b'\x00' * 8
    chunk = _make_chunk(header + sampwidth + ext + subformat)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_struct_error_s27_6():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = b'\x00\x00'
    chunk = _make_chunk(header + sampwidth + ext)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_bad_sample_width_s27_7():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 0)
    chunk = _make_chunk(header + sampwidth)
    with pytest.raises(wave.Error):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_bad_num_channels_s27_8():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 0, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    chunk = _make_chunk(header + sampwidth)
    with pytest.raises(wave.Error):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_valid_pcm_s27_9():
    reader = _make_reader()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 2, 44100, 176400, 4)
    sampwidth = struct.pack('<H', 16)
    chunk = _make_chunk(header + sampwidth)
    reader._read_fmt_chunk(chunk)
    assert reader._nchannels == 2
    assert reader._framerate == 44100
    assert reader._sampwidth == 2
    assert reader._framesize == 4
    assert reader._comptype == 'NONE'
    assert reader._compname == 'not compressed'

# === Segment 28 ===
import struct
import pytest
import wave

def _make_chunk_s28(data):

    class _Chunk:

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n):
            result = self._data[self._pos:self._pos + n]
            self._pos += n
            return result
    return _Chunk(data)

def _make_reader_s28():
    return wave.Wave_read.__new__(wave.Wave_read)

def test_read_fmt_chunk_struct_error_on_header_s28_1():
    reader = _make_reader_s28()
    chunk = _make_chunk_s28(b'\x01\x00')
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_struct_error_on_sampwidth_s28_2():
    reader = _make_reader_s28()
    data = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    chunk = _make_chunk_s28(data)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_short_subformat_s28_3():
    reader = _make_reader_s28()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 0)
    subformat = b'\x00' * 8
    chunk = _make_chunk_s28(header + sampwidth + ext + subformat)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_struct_error_s28_4():
    reader = _make_reader_s28()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = b'\x00\x00'
    chunk = _make_chunk_s28(header + sampwidth + ext)
    with pytest.raises(EOFError):
        reader._read_fmt_chunk(chunk)

def test_read_fmt_chunk_extensible_unknown_subformat_uuid_fails_s28_5(monkeypatch):
    reader = _make_reader_s28()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 0)
    subformat = b'\x00' * 16
    import uuid as uuid_mod

    def _boom(*args, **kwargs):
        raise ValueError('boom')
    monkeypatch.setattr(uuid_mod, 'UUID', _boom)
    chunk = _make_chunk_s28(header + sampwidth + ext + subformat)
    with pytest.raises(wave.Error) as excinfo:
        reader._read_fmt_chunk(chunk)
    assert 'unknown extended format' in str(excinfo.value)

def test_read_fmt_chunk_extensible_unknown_subformat_uuid_ok_s28_6():
    reader = _make_reader_s28()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 0)
    subformat = b'\x00' * 16
    chunk = _make_chunk_s28(header + sampwidth + ext + subformat)
    with pytest.raises(wave.Error) as excinfo:
        reader._read_fmt_chunk(chunk)
    assert 'unknown extended format' in str(excinfo.value)

def test_read_fmt_chunk_extensible_valid_pcm_s28_7():
    reader = _make_reader_s28()
    header = struct.pack('<HHLLH', wave.WAVE_FORMAT_EXTENSIBLE, 2, 44100, 176400, 4)
    sampwidth = struct.pack('<H', 16)
    ext = struct.pack('<HHL', 22, 16, 3)
    subformat = wave.KSDATAFORMAT_SUBTYPE_PCM
    chunk = _make_chunk_s28(header + sampwidth + ext + subformat)
    reader._read_fmt_chunk(chunk)
    assert reader._nchannels == 2
    assert reader._framerate == 44100
    assert reader._sampwidth == 2
    assert reader._framesize == 4
    assert reader._comptype == 'NONE'
    assert reader._compname == 'not compressed'

# === Segment 29 ===
import io
import struct
import pytest
import wave

def test_chunk_bigendian_strflag_s29_1(monkeypatch):
    data = b'RIFF' + struct.pack('>L', 4) + b'data'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=True)
    assert chunk.chunkname == b'RIFF'
    assert chunk.chunksize == 4
    assert chunk.seekable is True

def test_chunk_littleendian_strflag_s29_2():
    data = b'RIFF' + struct.pack('<L', 4) + b'data'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    assert chunk.chunkname == b'RIFF'
    assert chunk.chunksize == 4

def test_chunk_struct_error_raises_eoferror_s29_3():
    data = b'RIFF' + b'\x00\x00'
    f = io.BytesIO(data)
    with pytest.raises(EOFError):
        wave._Chunk(f)

def test_chunk_inclheader_subtracts_8_s29_4():
    data = b'RIFF' + struct.pack('>L', 12) + b'data'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, inclheader=True)
    assert chunk.chunksize == 4

def test_chunk_not_seekable_s29_5():

    class NoTell:

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def read(self, n=-1):
            if n < 0:
                n = len(self._data) - self._pos
            result = self._data[self._pos:self._pos + n]
            self._pos += len(result)
            return result
    data = b'RIFF' + struct.pack('>L', 4) + b'data'
    f = NoTell(data)
    chunk = wave._Chunk(f)
    assert chunk.seekable is False
    assert chunk.chunksize == 4

# === Segment 30 ===
import io
import struct
import wave
import pytest

def _make_chunk_s30(data=b'', align=True, bigendian=True, inclheader=False):
    """Build a _Chunk from a BytesIO containing a 4-byte name + 4-byte size + data."""
    name = b'TEST'
    size = struct.pack('>L' if bigendian else '<L', len(data))
    buf = io.BytesIO(name + size + data)
    return wave._Chunk(buf, align=align, bigendian=bigendian, inclheader=inclheader)

def test_skip_on_closed_file_raises_value_error_s30_1():
    """Line 198: skip() on a closed chunk raises ValueError."""
    chunk = _make_chunk_s30(b'abcdef')
    chunk.closed = True
    with pytest.raises(ValueError):
        chunk.skip()

def test_skip_seekable_seek_raises_oserror_falls_back_to_read_s30_2():
    """Branch 200->208 and lines 209-214: seekable but seek raises OSError,
    so we fall through to the read loop."""
    chunk = _make_chunk_s30(b'abcdefgh', align=False)
    assert chunk.seekable is True

    def bad_seek(*args, **kwargs):
        raise OSError('seek not supported')
    chunk.file.seek = bad_seek
    chunk.skip()
    assert chunk.size_read == chunk.chunksize

def test_skip_seekable_seek_oserror_read_loop_raises_eof_s30_3():
    """Lines 210-214: fallback read loop hits EOFError when read returns empty."""
    chunk = _make_chunk_s30(b'abcdefgh', align=False)
    assert chunk.seekable is True

    def bad_seek(*args, **kwargs):
        raise OSError('seek not supported')
    chunk.file.seek = bad_seek
    chunk.read = lambda size=-1: b''
    with pytest.raises(EOFError):
        chunk.skip()

def test_skip_seekable_seek_oserror_read_loop_multiple_iterations_s30_4():
    """Lines 210-214: fallback loop with chunksize > 8192 exercises min() and
    multiple read iterations."""
    big = b'x' * 9000
    chunk = _make_chunk_s30(big, align=False)
    assert chunk.seekable is True
    assert chunk.chunksize == 9000

    def bad_seek(*args, **kwargs):
        raise OSError('seek not supported')
    chunk.file.seek = bad_seek
    chunk.skip()
    assert chunk.size_read == chunk.chunksize

# === Segment 31 ===
import wave
import io
import pytest

def test_chunk_read_closed_file_s31_1():
    """Line 174: reading from a closed chunk raises ValueError."""
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.read(10)

def test_chunk_read_negative_size_and_alignment_s31_2():
    """Lines 178, 180, 186-187: negative size, size clamping, and alignment."""
    data = b'\x00\x01' * 100
    file = io.BytesIO(data)
    chunk = wave._Chunk(file)
    chunk.chunksize = 5
    chunk.align = True
    chunk.size_read = 0
    result = chunk.read(-1)
    assert len(result) == 5
    assert chunk.size_read == 6
    assert chunk.read(1) == b''

def test_chunk_read_size_clamped_s31_3():
    """Line 180: requested size larger than remaining chunk is clamped."""
    data = b'\x00\x01' * 100
    file = io.BytesIO(data)
    chunk = wave._Chunk(file)
    chunk.chunksize = 4
    chunk.align = False
    chunk.size_read = 0
    result = chunk.read(100)
    assert len(result) == 4
    assert chunk.size_read == 4

# === Segment 32 ===
import wave
import pytest

def test_chunk_seek_closed_file_s32_1():
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = True
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.seek(0)

def test_chunk_seek_not_seekable_s32_2():
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False
    chunk.seekable = False
    with pytest.raises(OSError, match='cannot seek'):
        chunk.seek(0)

def test_chunk_seek_whence_2_out_of_range_s32_3():
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False
    chunk.seekable = True
    chunk.size_read = 0
    chunk.chunksize = 10
    with pytest.raises(RuntimeError):
        chunk.seek(1, 2)

def test_chunk_seek_whence_2_valid_s32_4():

    class FakeFile:

        def __init__(self):
            self.seek_calls = []

        def seek(self, pos, whence=0):
            self.seek_calls.append((pos, whence))
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False
    chunk.seekable = True
    chunk.size_read = 0
    chunk.chunksize = 10
    chunk.offset = 100
    fake = FakeFile()
    chunk.file = fake
    chunk.seek(0, 2)
    assert chunk.size_read == 10
    assert fake.seek_calls == [(110, 0)]

# === Segment 33 ===
import struct
import wave
import pytest

def test_write_header_tell_raises_attributeerror_s33_1(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._headerwritten = False
    w._nframes = 0
    w._nchannels = 1
    w._sampwidth = 2
    w._framerate = 8000

    class FakeFile:

        def __init__(self):
            self.data = bytearray()

        def write(self, b):
            self.data.extend(b)

        def tell(self):
            raise AttributeError('no tell')
    fake = FakeFile()
    w._file = fake
    w._write_header(4)
    assert w._form_length_pos is None
    assert w._headerwritten is True
    assert w._datalength == 4
    assert w._nframes == 2
    assert bytes(fake.data[:4]) == b'RIFF'
    assert bytes(fake.data[4:8]) == struct.pack('<L', 36 + 4)

def test_write_header_tell_raises_oserror_s33_2(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._headerwritten = False
    w._nframes = 0
    w._nchannels = 1
    w._sampwidth = 2
    w._framerate = 8000

    class FakeFile:

        def __init__(self):
            self.data = bytearray()

        def write(self, b):
            self.data.extend(b)

        def tell(self):
            raise OSError('no tell')
    fake = FakeFile()
    w._file = fake
    w._write_header(4)
    assert w._form_length_pos is None
    assert w._headerwritten is True
    assert w._datalength == 4
    assert w._nframes == 2
    assert bytes(fake.data[:4]) == b'RIFF'
    assert bytes(fake.data[4:8]) == struct.pack('<L', 36 + 4)

# === Segment 34 ===
import wave
import pytest

def test_ensure_header_written_missing_framerate_s34_1(monkeypatch):
    w = wave.Wave_write.__new__(wave.Wave_write)
    w._headerwritten = False
    w._nchannels = 1
    w._sampwidth = 2
    w._framerate = 0
    with pytest.raises(wave.Error, match='sampling rate not specified'):
        w._ensure_header_written(0)

# === Segment 35 ===
import wave
import struct

def test_patchheader_returns_when_datawritten_equals_datalength_s35_1(tmp_path):
    path = tmp_path / 'test.wav'
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    nframes = 4
    data = b'\x00\x01' * nframes
    w = wave.open(str(path), 'wb')
    try:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.setnframes(nframes)
        w.writeframes(data)
        assert w._headerwritten is True
        assert w._datawritten == w._datalength
        assert w._datawritten == len(data)
        result = w._patchheader()
        assert result is None
        assert w._datawritten == w._datalength
    finally:
        w.close()
    with wave.open(str(path), 'rb') as r:
        assert r.getnchannels() == nchannels
        assert r.getsampwidth() == sampwidth
        assert r.getframerate() == framerate
        assert r.getnframes() == nframes
        assert r.readframes(nframes) == data

# === Segment 36 ===
import wave
import pytest

def test_chunk_close_skips_and_marks_closed_s36_1(monkeypatch):
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False
    skipped = []

    def fake_skip():
        skipped.append(True)
    monkeypatch.setattr(chunk, 'skip', fake_skip)
    chunk.close()
    assert skipped == [True]
    assert chunk.closed is True

def test_chunk_close_when_already_closed_does_nothing_s36_2(monkeypatch):
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = True

    def fake_skip():
        raise AssertionError('skip should not be called when already closed')
    monkeypatch.setattr(chunk, 'skip', fake_skip)
    chunk.close()
    assert chunk.closed is True

def test_chunk_close_marks_closed_even_if_skip_raises_s36_3(monkeypatch):
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False

    def fake_skip():
        raise RuntimeError('boom')
    monkeypatch.setattr(chunk, 'skip', fake_skip)
    with pytest.raises(RuntimeError, match='boom'):
        chunk.close()
    assert chunk.closed is True

# === Segment 37 ===
import wave
import pytest

def test_chunk_tell_on_closed_file_s37_1(monkeypatch):
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = True
    chunk.size_read = 0
    with pytest.raises(ValueError, match='I/O operation on closed file'):
        chunk.tell()

def test_chunk_tell_on_open_file_s37_2(monkeypatch):
    chunk = wave._Chunk.__new__(wave._Chunk)
    chunk.closed = False
    chunk.size_read = 42
    assert chunk.tell() == 42
