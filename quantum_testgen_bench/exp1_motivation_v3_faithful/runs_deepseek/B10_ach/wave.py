# === Segment 0 ===
import io
import os
import struct
import sys
import tempfile
import warnings
import pytest
import wave

def _make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=10, data=None, comptype=b'NONE', compname=b'not compressed'):
    """Build a minimal valid PCM WAVE file as bytes."""
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    framesize = nchannels * sampwidth
    datalength = len(data)
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, nchannels, framerate, nchannels * framerate * sampwidth, framesize, sampwidth * 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', datalength) + data
    riff = b'WAVE' + chunks
    return b'RIFF' + struct.pack('<L', len(riff)) + riff

def _write_temp_wave(tmp_path, **kwargs):
    path = tmp_path / 'test.wav'
    path.write_bytes(_make_wave_bytes(**kwargs))
    return str(path)

def _close_write(w):
    """Close a Wave_write, ignoring errors from unset parameters."""
    try:
        w.close()
    except wave.Error:
        pass

def test_module_all_exports_s0_1_s0_1_s0_1_s0_1_s0_1():
    assert set(wave.__all__) == {'open', 'Error', 'Wave_read', 'Wave_write'}

def test_error_is_exception_subclass_s0_2_s0_2_s0_2_s0_2_s0_2():
    assert issubclass(wave.Error, Exception)

def test_wave_format_constants_s0_3_s0_3_s0_3_s0_3_s0_3():
    assert wave.WAVE_FORMAT_PCM == 1
    assert wave.WAVE_FORMAT_EXTENSIBLE == 65534

def test_ksdataformat_subtype_pcm_length_s0_4_s0_4_s0_4_s0_4_s0_4():
    assert len(wave.KSDATAFORMAT_SUBTYPE_PCM) == 16

def test_open_read_mode_rb_s0_5_s0_5_s0_5_s0_5_s0_5(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        assert isinstance(w, wave.Wave_read)

def test_open_read_mode_r_s0_6_s0_6_s0_6_s0_6_s0_6(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'r') as w:
        assert isinstance(w, wave.Wave_read)

def test_open_write_mode_wb_s0_7_s0_7_s0_7_s0_7_s0_7(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    assert isinstance(w, wave.Wave_write)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.close()

def test_open_write_mode_w_s0_8_s0_8_s0_8_s0_8_s0_8(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'w')
    assert isinstance(w, wave.Wave_write)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.close()

def test_open_invalid_mode_s0_9_s0_9_s0_9_s0_9_s0_9(tmp_path):
    path = _write_temp_wave(tmp_path)
    with pytest.raises(wave.Error):
        wave.open(path, 'x')

def test_open_file_object_default_mode_read_s0_10_s0_10_s0_10_s0_10_s0_10(tmp_path):
    path = _write_temp_wave(tmp_path)
    with open(path, 'rb') as f:
        w = wave.open(f)
        try:
            assert isinstance(w, wave.Wave_read)
        finally:
            w.close()

def test_open_file_object_mode_from_attribute_s0_11_s0_11_s0_11_s0_11_s0_11(tmp_path):
    path = _write_temp_wave(tmp_path)
    with open(path, 'rb') as f:
        w = wave.open(f)
        try:
            assert isinstance(w, wave.Wave_read)
        finally:
            w.close()

def test_wave_read_getparams_s0_12_s0_12_s0_12_s0_12_s0_12(tmp_path):
    path = _write_temp_wave(tmp_path, nchannels=2, sampwidth=2, framerate=44100, nframes=100)
    with wave.open(path, 'rb') as w:
        params = w.getparams()
        assert params.nchannels == 2
        assert params.sampwidth == 2
        assert params.framerate == 44100
        assert params.nframes == 100
        assert params.comptype == 'NONE'
        assert params.compname == 'not compressed'

def test_wave_read_individual_getters_s0_13_s0_13_s0_13_s0_13_s0_13(tmp_path):
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=22050, nframes=50)
    with wave.open(path, 'rb') as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 1
        assert w.getframerate() == 22050
        assert w.getnframes() == 50
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'

def test_wave_read_getfp_returns_chunk_s0_14_s0_14_s0_14_s0_14_s0_14(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        fp = w.getfp()
        assert fp is not None
        assert fp.getname() == b'RIFF'

def test_wave_read_readframes_all_s0_15_s0_15_s0_15_s0_15_s0_15(tmp_path):
    data = bytes(range(20))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=20, data=data)
    with wave.open(path, 'rb') as w:
        assert w.readframes(20) == data

def test_wave_read_readframes_partial_s0_16_s0_16_s0_16_s0_16_s0_16(tmp_path):
    data = bytes(range(20))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=20, data=data)
    with wave.open(path, 'rb') as w:
        assert w.readframes(5) == data[:5]
        assert w.readframes(5) == data[5:10]

def test_wave_read_readframes_zero_s0_17_s0_17_s0_17_s0_17_s0_17(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        assert w.readframes(0) == b''

def test_wave_read_readframes_past_end_s0_18_s0_18_s0_18_s0_18_s0_18(tmp_path):
    data = bytes(range(10))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=10, data=data)
    with wave.open(path, 'rb') as w:
        assert w.readframes(100) == data
        assert w.readframes(1) == b''

def test_wave_read_tell_advances_s0_19_s0_19_s0_19_s0_19_s0_19(tmp_path):
    data = bytes(range(20))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=20, data=data)
    with wave.open(path, 'rb') as w:
        assert w.tell() == 0
        w.readframes(5)
        assert w.tell() == 5
        w.readframes(5)
        assert w.tell() == 10

def test_wave_read_rewind_s0_20_s0_20_s0_20_s0_20_s0_20(tmp_path):
    data = bytes(range(20))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=20, data=data)
    with wave.open(path, 'rb') as w:
        w.readframes(10)
        assert w.tell() == 10
        w.rewind()
        assert w.tell() == 0
        assert w.readframes(5) == data[:5]

def test_wave_read_setpos_s0_21_s0_21_s0_21_s0_21_s0_21(tmp_path):
    data = bytes(range(20))
    path = _write_temp_wave(tmp_path, nchannels=1, sampwidth=1, framerate=8000, nframes=20, data=data)
    with wave.open(path, 'rb') as w:
        w.setpos(10)
        assert w.tell() == 10
        assert w.readframes(5) == data[10:15]

def test_wave_read_setpos_out_of_range_s0_22_s0_22_s0_22_s0_22_s0_22(tmp_path):
    path = _write_temp_wave(tmp_path, nframes=10)
    with wave.open(path, 'rb') as w:
        with pytest.raises(wave.Error):
            w.setpos(-1)
        with pytest.raises(wave.Error):
            w.setpos(11)

def test_wave_read_multichannel_framesize_s0_23_s0_23_s0_23_s0_23_s0_23(tmp_path):
    data = bytes(range(40))
    path = _write_temp_wave(tmp_path, nchannels=2, sampwidth=2, framerate=8000, nframes=10, data=data)
    with wave.open(path, 'rb') as w:
        assert w.readframes(1) == data[:4]
        assert w.tell() == 1

def test_wave_read_context_manager_s0_24_s0_24_s0_24_s0_24_s0_24(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        assert w.getnchannels() == 1

def test_wave_read_close_s0_25_s0_25_s0_25_s0_25_s0_25(tmp_path):
    path = _write_temp_wave(tmp_path)
    w = wave.open(path, 'rb')
    w.close()
    assert w._file is None

def test_wave_read_not_riff_s0_26_s0_26_s0_26_s0_26_s0_26(tmp_path):
    path = tmp_path / 'bad.wav'
    path.write_bytes(b'XXXX' + b'\x00' * 40)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_not_wave_s0_27_s0_27_s0_27_s0_27_s0_27(tmp_path):
    path = tmp_path / 'bad.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', 4) + b'XXXX')
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_missing_fmt_s0_28_s0_28_s0_28_s0_28_s0_28(tmp_path):
    data = b'\x00' * 4
    chunks = b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    path = tmp_path / 'nofmt.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_missing_data_s0_29_s0_29_s0_29_s0_29_s0_29(tmp_path):
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    riff = b'WAVE' + chunks
    path = tmp_path / 'nodata.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_unknown_format_s0_30_s0_30_s0_30_s0_30_s0_30(tmp_path):
    fmt = struct.pack('<HHLLHH', 4660, 1, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    path = tmp_path / 'badfmt.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_bad_sample_width_s0_31_s0_31_s0_31_s0_31_s0_31(tmp_path):
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 0)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    path = tmp_path / 'badsw.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_read_bad_nchannels_s0_32_s0_32_s0_32_s0_32_s0_32(tmp_path):
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 0, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    path = tmp_path / 'badch.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

def test_wave_write_setparams_and_getparams_s0_33_s0_33_s0_33_s0_33_s0_33(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
        params = w.getparams()
        assert params.nchannels == 2
        assert params.sampwidth == 2
        assert params.framerate == 44100
        assert params.comptype == 'NONE'
        assert params.compname == 'not compressed'
    finally:
        w.close()

def test_wave_write_individual_setters_s0_34_s0_34_s0_34_s0_34_s0_34(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.setnframes(0)
        w.setcomptype('NONE', 'not compressed')
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 8000
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'
    finally:
        w.close()

def test_wave_write_getparams_before_all_set_s0_35_s0_35_s0_35_s0_35_s0_35(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.getparams()
    finally:
        _close_write(w)

def test_wave_write_getnchannels_unset_s0_36_s0_36_s0_36_s0_36_s0_36(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.getnchannels()
    finally:
        _close_write(w)

def test_wave_write_getsampwidth_unset_s0_37_s0_37_s0_37_s0_37_s0_37(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.getsampwidth()
    finally:
        _close_write(w)

def test_wave_write_getframerate_unset_s0_38_s0_38_s0_38_s0_38_s0_38(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.getframerate()
    finally:
        _close_write(w)

def test_wave_write_bad_nchannels_s0_39_s0_39_s0_39_s0_39_s0_39(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.setnchannels(0)
    finally:
        _close_write(w)

def test_wave_write_bad_sampwidth_s0_40_s0_40_s0_40_s0_40_s0_40(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.setsampwidth(0)
        with pytest.raises(wave.Error):
            w.setsampwidth(5)
    finally:
        _close_write(w)

def test_wave_write_bad_framerate_s0_41_s0_41_s0_41_s0_41_s0_41(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.setframerate(0)
        with pytest.raises(wave.Error):
            w.setframerate(-1)
    finally:
        _close_write(w)

def test_wave_write_bad_comptype_s0_42_s0_42_s0_42_s0_42_s0_42(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.setcomptype('ULAW', 'mu-law')
    finally:
        _close_write(w)

def test_wave_write_framerate_rounds_s0_43_s0_43_s0_43_s0_43_s0_43(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setframerate(8000.6)
        assert w.getframerate() == 8001
    finally:
        _close_write(w)

def test_wave_write_writeframes_s0_44_s0_44_s0_44_s0_44_s0_44(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytes(range(20))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data)
        assert w.getnframes() == 20
        assert w.tell() == 20
    finally:
        w.close()

def test_wave_write_writeframesraw_s0_45_s0_45_s0_45_s0_45_s0_45(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytes(range(20))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframesraw(data)
        assert w.getnframes() == 20
    finally:
        w.close()

def test_wave_write_roundtrip_s0_46_s0_46_s0_46_s0_46_s0_46(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytes(range(40))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(data)
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 2
        assert r.getframerate() == 44100
        assert r.getnframes() == 10
        assert r.readframes(10) == data

def test_wave_write_roundtrip_multiple_writes_s0_47_s0_47_s0_47_s0_47_s0_47(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytes(range(40))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data[:20])
        w.writeframes(data[20:])
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.getnframes() == 40
        assert r.readframes(40) == data

def test_wave_write_bytearray_input_s0_48_s0_48_s0_48_s0_48_s0_48(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytearray(range(20))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data)
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.readframes(20) == bytes(data)

def test_wave_write_memoryview_input_s0_49_s0_49_s0_49_s0_49_s0_49(tmp_path):
    path = str(tmp_path / 'out.wav')
    data = bytes(range(20))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(memoryview(data))
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.readframes(20) == data

def test_wave_write_no_channels_raises_s0_50_s0_50_s0_50_s0_50_s0_50(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with pytest.raises(wave.Error):
            w.writeframes(b'\x00\x00')
    finally:
        _close_write(w)

def test_wave_write_no_sampwidth_raises_s0_51_s0_51_s0_51_s0_51_s0_51(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        with pytest.raises(wave.Error):
            w.writeframes(b'\x00\x00')
    finally:
        _close_write(w)

def test_wave_write_no_framerate_raises_s0_52_s0_52_s0_52_s0_52_s0_52(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        with pytest.raises(wave.Error):
            w.writeframes(b'\x00\x00')
    finally:
        _close_write(w)

def test_wave_write_cannot_change_params_after_write_s0_53_s0_53_s0_53_s0_53_s0_53(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b'\x00')
        with pytest.raises(wave.Error):
            w.setnchannels(2)
        with pytest.raises(wave.Error):
            w.setsampwidth(2)
        with pytest.raises(wave.Error):
            w.setframerate(44100)
        with pytest.raises(wave.Error):
            w.setcomptype('NONE', 'x')
        with pytest.raises(wave.Error):
            w.setparams((2, 2, 44100, 0, 'NONE', 'x'))
    finally:
        w.close()

def test_wave_write_setnframes_s0_54_s0_54_s0_54_s0_54_s0_54(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.setnframes(100)
        w.writeframes(b'\x00' * 10)
        assert w.getnframes() == 10
    finally:
        w.close()

def test_wave_write_context_manager_s0_55_s0_55_s0_55_s0_55_s0_55(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    with w:
        w.writeframes(b'\x00' * 10)
    assert os.path.exists(path)

def test_wave_write_close_without_data_s0_56_s0_56_s0_56_s0_56_s0_56(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.close()
    with wave.open(path, 'rb') as r:
        assert r.getnframes() == 0

def test_chunk_read_and_tell_s0_57_s0_57_s0_57_s0_57_s0_57():
    data = b'TEST' + struct.pack('<L', 8) + b'12345678'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    assert chunk.getname() == b'TEST'
    assert chunk.chunksize == 8
    assert chunk.tell() == 0
    assert chunk.read(4) == b'1234'
    assert chunk.tell() == 4
    assert chunk.read(4) == b'5678'
    assert chunk.tell() == 8
    assert chunk.read(4) == b''

def test_chunk_read_all_s0_58_s0_58_s0_58_s0_58_s0_58():
    data = b'TEST' + struct.pack('<L', 4) + b'abcd'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    assert chunk.read() == b'abcd'

def test_chunk_seek_s0_59_s0_59_s0_59_s0_59_s0_59():
    data = b'TEST' + struct.pack('<L', 8) + b'12345678'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    chunk.seek(4)
    assert chunk.tell() == 4
    assert chunk.read(4) == b'5678'

def test_chunk_seek_out_of_range_s0_60_s0_60_s0_60_s0_60_s0_60():
    data = b'TEST' + struct.pack('<L', 4) + b'abcd'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    with pytest.raises(RuntimeError):
        chunk.seek(10)

def test_chunk_close_s0_61_s0_61_s0_61_s0_61_s0_61():
    data = b'TEST' + struct.pack('<L', 4) + b'abcd'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    chunk.close()
    assert chunk.closed
    with pytest.raises(ValueError):
        chunk.read(1)

def test_chunk_eof_on_short_name_s0_62_s0_62_s0_62_s0_62_s0_62():
    f = io.BytesIO(b'AB')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_eof_on_short_size_s0_63_s0_63_s0_63_s0_63_s0_63():
    f = io.BytesIO(b'TEST' + b'\x00\x00')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_skip_s0_64_s0_64_s0_64_s0_64_s0_64():
    data = b'TEST' + struct.pack('<L', 8) + b'12345678' + b'EXTRA'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False)
    chunk.skip()
    assert f.read() == b'EXTRA'

def test_chunk_align_odd_size_s0_65_s0_65_s0_65_s0_65_s0_65():
    data = b'TEST' + struct.pack('<L', 3) + b'abc' + b'\x00' + b'EXTRA'
    f = io.BytesIO(data)
    chunk = wave._Chunk(f, bigendian=False, align=True)
    assert chunk.read() == b'abc'
    assert f.read() == b'EXTRA'

def test_byteswap_2byte_s0_66_s0_66_s0_66_s0_66_s0_66():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 2) == b'\x02\x01\x04\x03'

def test_byteswap_4byte_s0_67_s0_67_s0_67_s0_67_s0_67():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 4) == b'\x04\x03\x02\x01'

def test_byteswap_1byte_s0_68_s0_68_s0_68_s0_68_s0_68():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 1) == data

def test_wave_read_getmarkers_deprecated_s0_69_s0_69_s0_69_s0_69_s0_69(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert w.getmarkers() is None

def test_wave_read_getmark_deprecated_s0_70_s0_70_s0_70_s0_70_s0_70(tmp_path):
    path = _write_temp_wave(tmp_path)
    with wave.open(path, 'rb') as w:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error):
                w.getmark(0)

def test_wave_write_getmarkers_deprecated_s0_71_s0_71_s0_71_s0_71_s0_71(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert w.getmarkers() is None
    finally:
        _close_write(w)

def test_wave_write_setmark_deprecated_s0_72_s0_72_s0_72_s0_72_s0_72(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error):
                w.setmark(0, 0, 'x')
    finally:
        _close_write(w)

def test_wave_write_getmark_deprecated_s0_73_s0_73_s0_73_s0_73_s0_73(tmp_path):
    path = str(tmp_path / 'out.wav')
    w = wave.open(path, 'wb')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(wave.Error):
                w.getmark(0)
    finally:
        _close_write(w)

def test_wave_read_extensible_pcm_s0_74_s0_74_s0_74_s0_74_s0_74(tmp_path):
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    data = b'\x00' * 20
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_EXTENSIBLE, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt += struct.pack('<HHL', 22, sampwidth * 8, 0)
    fmt += wave.KSDATAFORMAT_SUBTYPE_PCM
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    path = tmp_path / 'ext.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with wave.open(str(path), 'rb') as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 8000
        assert w.readframes(10) == data

def test_wave_read_extensible_unknown_subformat_s0_75_s0_75_s0_75_s0_75_s0_75(tmp_path):
    nchannels = 1
    sampwidth = 2
    framerate = 8000
    data = b'\x00' * 20
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_EXTENSIBLE, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth, sampwidth * 8)
    fmt += struct.pack('<HHL', 22, sampwidth * 8, 0)
    fmt += b'\x00' * 16
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    path = tmp_path / 'extbad.wav'
    path.write_bytes(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(wave.Error):
        wave.open(str(path), 'rb')

@pytest.mark.parametrize('sampwidth', [1, 2, 3, 4])
def test_wave_roundtrip_sampwidths_s0_76_s0_76_s0_76_s0_76_s0_76(tmp_path, sampwidth):
    path = str(tmp_path / f'sw{sampwidth}.wav')
    nframes = 10
    data = bytes(range(nframes * sampwidth))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(sampwidth)
        w.setframerate(8000)
        w.writeframes(data)
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.getsampwidth() == sampwidth
        assert r.getnframes() == nframes
        assert r.readframes(nframes) == data

@pytest.mark.parametrize('nchannels', [1, 2, 4])
def test_wave_roundtrip_channels_s0_77_s0_77_s0_77_s0_77_s0_77(tmp_path, nchannels):
    path = str(tmp_path / f'ch{nchannels}.wav')
    sampwidth = 2
    nframes = 10
    data = bytes(range(nframes * nchannels * sampwidth))
    w = wave.open(path, 'wb')
    try:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(8000)
        w.writeframes(data)
    finally:
        w.close()
    with wave.open(path, 'rb') as r:
        assert r.getnchannels() == nchannels
        assert r.getnframes() == nframes
        assert r.readframes(nframes) == data
import io
import os
import struct
import sys
import tempfile
import warnings
import pytest
import wave

def _make_wave_bytes_s1(nchannels=1, sampwidth=2, framerate=8000, nframes=4, data=None, fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b'', data_chunk_id=b'data'):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    fmt_payload = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, nchannels * framerate * sampwidth, nchannels * sampwidth)
    fmt_payload += struct.pack('<H', sampwidth * 8)
    fmt_payload += extra_fmt
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    if len(fmt_payload) & 1:
        fmt_chunk += b'\x00'
    data_chunk = data_chunk_id + struct.pack('<L', len(data)) + data
    if len(data) & 1:
        data_chunk += b'\x00'
    body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<L', len(body)) + body

def test_open_invalid_mode_raises_error_s1_1_s0_78_s0_78_s0_78_s0_78():
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(b''), 'x')

def test_open_mode_from_file_attribute_s1_2_s0_79_s0_79_s0_79_s0_79():
    buf = io.BytesIO(_make_wave_bytes_s1())
    buf.mode = 'rb'
    r = wave.open(buf)
    assert r.getnchannels() == 1
    r.close()

def test_open_default_mode_rb_for_bytesio_s1_3_s0_80_s0_80_s0_80_s0_80():
    buf = io.BytesIO(_make_wave_bytes_s1())
    r = wave.open(buf)
    assert isinstance(r, wave.Wave_read)
    r.close()

def test_wave_read_not_riff_s1_4_s0_81_s0_81_s0_81_s0_81():
    with pytest.raises(wave.Error, match='RIFF'):
        wave.open(io.BytesIO(b'XXXX' + b'\x00' * 20))

def test_wave_read_not_wave_s1_5_s0_82_s0_82_s0_82_s0_82():
    body = b'XXXX' + b'\x00' * 20
    data = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='not a WAVE'):
        wave.open(io.BytesIO(data))

def test_wave_read_data_before_fmt_s1_6_s0_83_s0_83_s0_83_s0_83():
    data_payload = b'\x00\x00'
    data_chunk = b'data' + struct.pack('<L', len(data_payload)) + data_payload
    body = b'WAVE' + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='data chunk before fmt'):
        wave.open(io.BytesIO(raw))

def test_wave_read_missing_data_chunk_s1_7_s0_84_s0_84_s0_84_s0_84():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1) + struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    body = b'WAVE' + fmt_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='missing'):
        wave.open(io.BytesIO(raw))

def test_wave_read_unknown_format_tag_s1_8_s0_85_s0_85_s0_85_s0_85():
    raw = _make_wave_bytes_s1(fmt_tag=4660)
    with pytest.raises(wave.Error, match='unknown format'):
        wave.open(io.BytesIO(raw))

def test_wave_read_bad_sample_width_zero_s1_9_s0_86_s0_86_s0_86_s0_86():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1)
    fmt_payload += struct.pack('<H', 0)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='bad sample width'):
        wave.open(io.BytesIO(raw))

def test_wave_read_bad_nchannels_zero_s1_10_s0_87_s0_87_s0_87_s0_87():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 0, 8000, 0, 0)
    fmt_payload += struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='bad # of channels'):
        wave.open(io.BytesIO(raw))

def test_wave_read_extensible_unknown_subformat_s1_11_s0_88_s0_88_s0_88_s0_88():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 16
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    with pytest.raises(wave.Error, match='unknown extended format'):
        wave.open(io.BytesIO(raw))

def test_wave_read_extensible_pcm_ok_s1_12_s0_89_s0_89_s0_89_s0_89():
    extra = struct.pack('<HHL', 22, 16, 0) + wave.KSDATAFORMAT_SUBTYPE_PCM
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.open(io.BytesIO(raw))
    assert r.getsampwidth() == 2
    r.close()

def test_wave_read_setpos_out_of_range_s1_13_s0_90_s0_90_s0_90_s0_90():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nframes=4)))
    with pytest.raises(wave.Error, match='position not in range'):
        r.setpos(-1)
    with pytest.raises(wave.Error, match='position not in range'):
        r.setpos(100)
    r.close()

def test_wave_read_readframes_zero_returns_empty_s1_14_s0_91_s0_91_s0_91_s0_91():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nframes=4)))
    assert r.readframes(0) == b''
    r.close()

def test_wave_read_rewind_and_tell_s1_15_s0_92_s0_92_s0_92_s0_92():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nframes=4)))
    r.readframes(2)
    assert r.tell() == 2
    r.rewind()
    assert r.tell() == 0
    r.close()

def test_wave_read_getparams_namedtuple_s1_16_s0_93_s0_93_s0_93_s0_93():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nchannels=2, sampwidth=2, framerate=44100, nframes=10)))
    p = r.getparams()
    assert p.nchannels == 2
    assert p.sampwidth == 2
    assert p.framerate == 44100
    assert p.nframes == 10
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'
    r.close()

def test_wave_read_getmarkers_deprecated_s1_17_s0_94_s0_94_s0_94_s0_94():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert r.getmarkers() is None
    r.close()

def test_wave_read_getmark_raises_s1_18_s0_95_s0_95_s0_95_s0_95():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error, match='no marks'):
            r.getmark(1)
    r.close()

def test_wave_read_context_manager_s1_19_s0_96_s0_96_s0_96_s0_96():
    with wave.open(io.BytesIO(_make_wave_bytes_s1())) as r:
        assert r.getnchannels() == 1

def test_wave_read_from_filename_s1_20_s0_97_s0_97_s0_97_s0_97(tmp_path):
    p = tmp_path / 'a.wav'
    p.write_bytes(_make_wave_bytes_s1())
    with wave.open(str(p)) as r:
        assert r.getnframes() == 4

def test_wave_read_from_filename_error_closes_file_s1_21_s0_98_s0_98_s0_98_s0_98(tmp_path):
    p = tmp_path / 'bad.wav'
    p.write_bytes(b'not a wave file at all')
    with pytest.raises(wave.Error):
        wave.open(str(p))

def test_wave_write_setnchannels_bad_s1_22_s0_99_s0_99_s0_99_s0_99():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad # of channels'):
        w.setnchannels(0)

def test_wave_write_setsampwidth_bad_s1_23_s0_100_s0_100_s0_100_s0_100():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad sample width'):
        w.setsampwidth(0)
    with pytest.raises(wave.Error, match='bad sample width'):
        w.setsampwidth(5)

def test_wave_write_setframerate_bad_s1_24_s0_101_s0_101_s0_101_s0_101():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad frame rate'):
        w.setframerate(0)
    with pytest.raises(wave.Error, match='bad frame rate'):
        w.setframerate(-1)

def test_wave_write_setcomptype_unsupported_s1_25_s0_102_s0_102_s0_102_s0_102():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='unsupported compression'):
        w.setcomptype('ULAW', 'mu-law')

def test_wave_write_getters_before_set_s1_26_s0_103_s0_103_s0_103_s0_103():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='number of channels not set'):
        w.getnchannels()
    with pytest.raises(wave.Error, match='sample width not set'):
        w.getsampwidth()
    with pytest.raises(wave.Error, match='frame rate not set'):
        w.getframerate()
    with pytest.raises(wave.Error, match='not all parameters set'):
        w.getparams()

def test_wave_write_change_params_after_write_s1_27_s0_104_s0_104_s0_104_s0_104():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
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
    w.close()

def test_wave_write_ensure_header_missing_params_s1_28_s0_105_s0_105_s0_105_s0_105():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='# channels not specified'):
        w.writeframes(b'')
    w2 = wave.Wave_write(io.BytesIO())
    w2.setnchannels(1)
    with pytest.raises(wave.Error, match='sample width not specified'):
        w2.writeframes(b'')
    w3 = wave.Wave_write(io.BytesIO())
    w3.setnchannels(1)
    w3.setsampwidth(2)
    with pytest.raises(wave.Error, match='sampling rate not specified'):
        w3.writeframes(b'')

def test_wave_write_setmark_raises_s1_29_s0_106_s0_106_s0_106_s0_106():
    w = wave.Wave_write(io.BytesIO())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error, match='setmark'):
            w.setmark(1, 0, 'x')

def test_wave_write_getmark_raises_s1_30_s0_107_s0_107_s0_107_s0_107():
    w = wave.Wave_write(io.BytesIO())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(wave.Error, match='no marks'):
            w.getmark(1)

def test_wave_write_getmarkers_returns_none_s1_31_s0_108_s0_108_s0_108_s0_108():
    w = wave.Wave_write(io.BytesIO())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert w.getmarkers() is None

def test_wave_write_roundtrip_with_memoryview_s1_32_s0_109_s0_109_s0_109_s0_109():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = memoryview(b'\x01\x02\x03\x04')
    w.writeframes(data)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.readframes(2) == b'\x01\x02\x03\x04'
    r.close()

def test_wave_write_roundtrip_bytearray_s1_33_s0_110_s0_110_s0_110_s0_110():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(bytearray(b'\x01\x02\x03'))
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.readframes(3) == b'\x01\x02\x03'
    r.close()

def test_wave_write_tell_and_getnframes_s1_34_s0_111_s0_111_s0_111_s0_111():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 3)
    assert w.tell() == 3
    assert w.getnframes() == 3
    w.close()

def test_wave_write_setparams_and_getparams_s1_35_s0_112_s0_112_s0_112_s0_112():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    p = w.getparams()
    assert p.nchannels == 2
    assert p.sampwidth == 2
    assert p.framerate == 44100
    assert p.comptype == 'NONE'
    w.close()

def test_wave_write_context_manager_s1_36_s0_113_s0_113_s0_113_s0_113(tmp_path):
    p = tmp_path / 'out.wav'
    with wave.open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00' * 4)
    with wave.open(str(p), 'rb') as r:
        assert r.getnframes() == 4

def test_wave_write_close_idempotent_s1_37_s0_114_s0_114_s0_114_s0_114():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    w.close()

def test_wave_write_patchheader_after_partial_write_s1_38_s0_115_s0_115_s0_115_s0_115():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(10)
    w.writeframes(b'\x00\x00' * 2)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 2
    r.close()

def test_wave_write_setframerate_rounds_s1_39_s0_116_s0_116_s0_116_s0_116():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    w.close()

def test_wave_write_from_filename_error_closes_s1_40_s0_117_s0_117_s0_117_s0_117(tmp_path):
    p = tmp_path / 'x.wav'
    w = wave.Wave_write(str(p))
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00')
    w.close()
    assert os.path.exists(str(p))

def test_chunk_read_align_odd_size_s1_41_s0_118_s0_118_s0_118_s0_118():
    payload = b'abc'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload + b'\x00'
    f = io.BytesIO(raw)
    c = wave._Chunk(f, align=True, bigendian=False)
    assert c.getname() == b'abcd'
    assert c.read() == b'abc'
    assert c.size_read == 4
    c.close()

def test_chunk_read_no_align_odd_size_s1_42_s0_119_s0_119_s0_119_s0_119():
    payload = b'abc'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload
    f = io.BytesIO(raw)
    c = wave._Chunk(f, align=False, bigendian=False)
    assert c.read() == b'abc'
    assert c.size_read == 3
    c.close()

def test_chunk_seek_whence_1_and_2_s1_43_s0_120_s0_120_s0_120_s0_120():
    payload = b'0123456789'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    c.read(2)
    c.seek(3, 1)
    assert c.tell() == 5
    c.seek(-2, 2)
    assert c.tell() == 8
    c.close()

def test_chunk_seek_out_of_range_s1_44_s0_121_s0_121_s0_121_s0_121():
    payload = b'0123456789'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(RuntimeError):
        c.seek(-1, 0)
    with pytest.raises(RuntimeError):
        c.seek(100, 0)
    c.close()

def test_chunk_operations_on_closed_s1_45_s0_122_s0_122_s0_122_s0_122():
    payload = b'0123456789'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)
    with pytest.raises(ValueError):
        c.seek(0)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.skip()

def test_chunk_eof_on_short_name_s1_46_s0_123_s0_123_s0_123_s0_123():
    f = io.BytesIO(b'ab')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_eof_on_short_size_s1_47_s0_124_s0_124_s0_124_s0_124():
    f = io.BytesIO(b'abcd\x00\x00')
    with pytest.raises(EOFError):
        wave._Chunk(f, bigendian=False)

def test_chunk_inclheader_subtracts_8_s1_48_s0_125_s0_125_s0_125_s0_125():
    payload = b'0123456789'
    raw = b'abcd' + struct.pack('<L', len(payload) + 8) + payload
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False, inclheader=True)
    assert c.chunksize == len(payload)
    c.close()

def test_chunk_skip_non_seekable_s1_49_s0_126_s0_126_s0_126_s0_126():

    class NonSeekable:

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
    payload = b'0123456789'
    raw = b'abcd' + struct.pack('<L', len(payload)) + payload
    f = NonSeekable(raw)
    c = wave._Chunk(f, bigendian=False)
    assert c.seekable is False
    c.skip()
    assert c.size_read == len(payload)
    c.close()

def test_chunk_skip_eof_non_seekable_s1_50_s0_127_s0_127_s0_127_s0_127():

    class NonSeekable:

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
    raw = b'abcd' + struct.pack('<L', 100) + b'short'
    f = NonSeekable(raw)
    c = wave._Chunk(f, bigendian=False)
    with pytest.raises(EOFError):
        c.skip()

def test_byteswap_roundtrip_s1_51_s0_128_s0_128_s0_128_s0_128():
    data = b'\x01\x02\x03\x04\x05\x06'
    swapped = wave._byteswap(data, 2)
    assert swapped == b'\x02\x01\x04\x03\x06\x05'
    assert wave._byteswap(swapped, 2) == data

def test_wave_read_odd_data_chunk_alignment_s1_52_s0_129_s0_129_s0_129_s0_129():
    data = b'\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=3, data=data)
    r = wave.open(io.BytesIO(raw))
    assert r.readframes(3) == data
    r.close()

def test_wave_read_extra_chunk_before_data_s1_53_s0_130_s0_130_s0_130_s0_130():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1) + struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    extra_payload = b'hello'
    extra_chunk = b'LIST' + struct.pack('<L', len(extra_payload)) + extra_payload + b'\x00'
    data_payload = b'\x00\x01'
    data_chunk = b'data' + struct.pack('<L', len(data_payload)) + data_payload
    body = b'WAVE' + fmt_chunk + extra_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.open(io.BytesIO(raw))
    assert r.readframes(2) == data_payload
    r.close()

def test_wave_read_truncated_fmt_chunk_s1_54_s0_131_s0_131_s0_131_s0_131():
    fmt_payload = b'\x01\x00'
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        wave.open(io.BytesIO(raw))

def test_wave_read_truncated_sampwidth_s1_55_s0_132_s0_132_s0_132_s0_132():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        wave.open(io.BytesIO(raw))

def test_wave_read_extensible_truncated_subformat_s1_56_s0_133_s0_133_s0_133_s0_133():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 4
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    with pytest.raises(EOFError):
        wave.open(io.BytesIO(raw))

def test_wave_read_setpos_then_read_s1_57_s0_134_s0_134_s0_134_s0_134():
    data = b'\x00\x01\x02\x03\x04\x05\x06\x07'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=8, data=data)
    r = wave.open(io.BytesIO(raw))
    r.setpos(4)
    assert r.readframes(4) == b'\x04\x05\x06\x07'
    r.close()

def test_wave_read_readframes_past_end_s1_58_s0_135_s0_135_s0_135_s0_135():
    data = b'\x00\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=data)
    r = wave.open(io.BytesIO(raw))
    assert r.readframes(100) == data
    assert r.readframes(1) == b''
    r.close()

def test_wave_write_empty_close_writes_header_s1_59_s0_136_s0_136_s0_136_s0_136():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 0
    r.close()

def test_wave_write_writeframesraw_no_patch_s1_60_s0_137_s0_137_s0_137_s0_137():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x00' * 2)
    assert w.tell() == 2
    w.close()

def test_wave_write_roundtrip_multichannel_s1_61_s0_138_s0_138_s0_138_s0_138():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    frames = b'\x01\x00\x02\x00' * 5
    w.writeframes(frames)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnchannels() == 2
    assert r.getnframes() == 5
    assert r.readframes(5) == frames
    r.close()

def test_wave_write_roundtrip_sampwidth_1_s1_62_s0_139_s0_139_s0_139_s0_139():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x10 0')
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getsampwidth() == 1
    assert r.readframes(3) == b'\x10 0'
    r.close()

def test_wave_write_roundtrip_sampwidth_4_s1_63_s0_140_s0_140_s0_140_s0_140():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(4)
    w.setframerate(8000)
    frames = b'\x01\x02\x03\x04' * 3
    w.writeframes(frames)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getsampwidth() == 4
    assert r.readframes(3) == frames
    r.close()

def test_wave_write_getcomptype_default_s1_64_s0_141_s0_141_s0_141_s0_141():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setcomptype('NONE', 'not compressed')
    assert w.getcomptype() == 'NONE'
    assert w.getcompname() == 'not compressed'
    w.close()

def test_wave_write_setnframes_then_write_s1_65_s0_142_s0_142_s0_142_s0_142():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(4)
    w.writeframes(b'\x00\x00' * 4)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 4
    r.close()

def test_wave_write_writeframesraw_memoryview_s1_66_s0_143_s0_143_s0_143_s0_143():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(memoryview(b'\x00\x00' * 2))
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 2
    r.close()

def test_wave_write_writeframesraw_array_s1_67_s0_144_s0_144_s0_144_s0_144():
    import array
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    a = array.array('h', [1, 2, 3])
    w.writeframesraw(a)
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 3
    r.close()

def test_wave_read_getfp_returns_chunk_s1_68_s0_145_s0_145_s0_145_s0_145():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    assert isinstance(r.getfp(), wave._Chunk)
    r.close()

def test_wave_read_close_then_del_s1_69_s0_146_s0_146_s0_146_s0_146():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    r.close()
    r.close()

def test_wave_write_close_then_del_s1_70_s0_147_s0_147_s0_147_s0_147():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    w.close()

def test_wave_read_from_filename_missing_s1_71_s0_148_s0_148_s0_148_s0_148(tmp_path):
    with pytest.raises(FileNotFoundError):
        wave.open(str(tmp_path / 'nope.wav'))

def test_wave_write_from_filename_roundtrip_s1_72_s0_149_s0_149_s0_149_s0_149(tmp_path):
    p = tmp_path / 'rt.wav'
    with wave.open(str(p), 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b'\x00\x00\x00\x00' * 3)
    with wave.open(str(p), 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getframerate() == 22050
        assert r.getnframes() == 3

def test_wave_read_no_data_chunk_after_fmt_s1_73_s0_150_s0_150_s0_150_s0_150():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1) + struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    body = b'WAVE' + fmt_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='missing'):
        wave.open(io.BytesIO(raw))

def test_wave_read_empty_riff_s1_74_s0_151_s0_151_s0_151_s0_151():
    body = b'WAVE'
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(wave.Error, match='missing'):
        wave.open(io.BytesIO(raw))

def test_wave_write_setparams_then_getparams_roundtrip_s1_75_s0_152_s0_152_s0_152_s0_152():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    p = w.getparams()
    assert p == (1, 2, 8000, 0, 'NONE', 'not compressed')
    w.close()

def test_wave_write_writeframesraw_after_close_raises_s1_76_s0_153_s0_153_s0_153_s0_153():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    with pytest.raises(Exception):
        w.writeframesraw(b'\x00\x00')

def test_wave_write_setframerate_float_rounds_s1_77_s0_154_s0_154_s0_154_s0_154():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(44100.4)
    assert w.getframerate() == 44100
    w.close()

def test_wave_write_setframerate_float_rounds_up_s1_78_s0_155_s0_155_s0_155_s0_155():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(44100.6)
    assert w.getframerate() == 44101
    w.close()

def test_wave_write_setnchannels_negative_s1_79_s0_156_s0_156_s0_156_s0_156():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad # of channels'):
        w.setnchannels(-1)

def test_wave_write_setsampwidth_negative_s1_80_s0_157_s0_157_s0_157_s0_157():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad sample width'):
        w.setsampwidth(-1)

def test_wave_write_setframerate_negative_s1_81_s0_158_s0_158_s0_158_s0_158():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='bad frame rate'):
        w.setframerate(-5)

def test_wave_write_setcomptype_none_ok_s1_82_s0_159_s0_159_s0_159_s0_159():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setcomptype('NONE', 'not compressed')
    assert w.getcomptype() == 'NONE'
    w.close()

def test_wave_write_setcomptype_empty_string_s1_83_s0_160_s0_160_s0_160_s0_160():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='unsupported compression'):
        w.setcomptype('', '')

def test_wave_write_setcomptype_lowercase_none_s1_84_s0_161_s0_161_s0_161_s0_161():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match='unsupported compression'):
        w.setcomptype('none', 'not compressed')

def test_wave_write_writeframesraw_empty_data_s1_85_s0_162_s0_162_s0_162_s0_162():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'')
    assert w.tell() == 0
    w.close()

def test_wave_write_writeframes_empty_data_s1_86_s0_163_s0_163_s0_163_s0_163():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'')
    w.close()
    buf.seek(0)
    r = wave.open(buf)
    assert r.getnframes() == 0
    r.close()

def test_wave_read_readframes_after_rewind_s1_87_s0_164_s0_164_s0_164_s0_164():
    data = b'\x00\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=data)
    r = wave.open(io.BytesIO(raw))
    assert r.readframes(2) == b'\x00\x01'
    r.rewind()
    assert r.readframes(2) == b'\x00\x01'
    r.close()

def test_wave_read_setpos_zero_s1_88_s0_165_s0_165_s0_165_s0_165():
    data = b'\x00\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=data)
    r = wave.open(io.BytesIO(raw))
    r.setpos(0)
    assert r.readframes(4) == data
    r.close()

def test_wave_read_setpos_at_end_s1_89_s0_166_s0_166_s0_166_s0_166():
    data = b'\x00\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=data)
    r = wave.open(io.BytesIO(raw))
    r.setpos(4)
    assert r.readframes(1) == b''
    r.close()

def test_wave_read_getnchannels_getnframes_s1_90_s0_167_s0_167_s0_167_s0_167():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nchannels=2, nframes=7)))
    assert r.getnchannels() == 2
    assert r.getnframes() == 7
    r.close()

def test_wave_read_getsampwidth_getframerate_s1_91_s0_168_s0_168_s0_168_s0_168():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(sampwidth=2, framerate=22050)))
    assert r.getsampwidth() == 2
    assert r.getframerate() == 22050
    r.close()

def test_wave_read_getcomptype_getcompname_s1_92_s0_169_s0_169_s0_169_s0_169():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    assert r.getcomptype() == 'NONE'
    assert r.getcompname() == 'not compressed'
    r.close()

def test_wave_read_tell_initial_s1_93_s0_170_s0_170_s0_170_s0_170():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    assert r.tell() == 0
    r.close()

def test_wave_read_tell_after_read_s1_94_s0_171_s0_171_s0_171_s0_171():
    data = b'\x00\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=data)
    r = wave.open(io.BytesIO(raw))
    r.readframes(2)
    assert r.tell() == 2
    r.close()

def test_wave_write_getnframes_after_write_s1_95_s0_172_s0_172_s0_172_s0_172():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00\x00' * 5)
    assert w.getnframes() == 5
    w.close()

def test_wave_write_writeframesraw_returns_none_s1_96_s0_173_s0_173_s0_173_s0_173():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    assert w.writeframesraw(b'\x00\x00') is None
    w.close()

def test_wave_write_writeframes_returns_none_s1_97_s0_174_s0_174_s0_174_s0_174():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    assert w.writeframes(b'\x00\x00') is None
    w.close()

def test_wave_read_readframes_returns_bytes_s1_98_s0_175_s0_175_s0_175_s0_175():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1(nframes=2)))
    out = r.readframes(2)
    assert isinstance(out, bytes)
    r.close()

def test_wave_read_getparams_returns_namedtuple_s1_99_s0_176_s0_176_s0_176_s0_176():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    p = r.getparams()
    assert isinstance(p, tuple)
    assert p.nchannels == 1
    r.close()

def test_wave_write_getparams_returns_namedtuple_s1_100_s0_177_s0_177_s0_177_s0_177():
    w = wave.Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    p = w.getparams()
    assert isinstance(p, tuple)
    assert p.nchannels == 1
    w.close()

def test_wave_read_enter_returns_self_s1_101_s0_178_s0_178_s0_178_s0_178():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    assert r.__enter__() is r
    r.close()

def test_wave_read_exit_closes_s1_102_s0_179_s0_179_s0_179_s0_179():
    r = wave.open(io.BytesIO(_make_wave_bytes_s1()))
    r.__exit__(None, None, None)
    assert r._file is None

def test_wave_write_exit_closes_s1_103_s0_180_s0_180_s0_180_s0_180():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.__exit__(None, None, None)
    assert w._file is None

def test_wave_read_initfp_direct_s1_104_s0_181_s0_181_s0_181_s0_181():
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    r.initfp(io.BytesIO(_make_wave_bytes_s1()))
    assert r.getnchannels() == 1
    r.close()

def test_wave_read_initfp_bad_riff_s1_105_s0_182_s0_182_s0_182_s0_182():
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='RIFF'):
        r.initfp(io.BytesIO(b'XXXX' + b'\x00' * 20))

def test_wave_read_initfp_bad_wave_s1_106_s0_183_s0_183_s0_183_s0_183():
    body = b'XXXX' + b'\x00' * 20
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='not a WAVE'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_data_before_fmt_s1_107_s0_184_s0_184_s0_184_s0_184():
    data_payload = b'\x00\x00'
    data_chunk = b'data' + struct.pack('<L', len(data_payload)) + data_payload
    body = b'WAVE' + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='data chunk before fmt'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_missing_chunks_s1_108_s0_185_s0_185_s0_185_s0_185():
    body = b'WAVE'
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='missing'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_unknown_format_s1_109_s0_186_s0_186_s0_186_s0_186():
    raw = _make_wave_bytes_s1(fmt_tag=39321)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='unknown format'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_bad_sample_width_s1_110_s0_187_s0_187_s0_187_s0_187():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1)
    fmt_payload += struct.pack('<H', 0)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='bad sample width'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_bad_nchannels_s1_111_s0_188_s0_188_s0_188_s0_188():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 0, 8000, 0, 0)
    fmt_payload += struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='bad # of channels'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_unknown_subformat_s1_112_s0_189_s0_189_s0_189_s0_189():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 16
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='unknown extended format'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_pcm_s1_113_s0_190_s0_190_s0_190_s0_190():
    extra = struct.pack('<HHL', 22, 16, 0) + wave.KSDATAFORMAT_SUBTYPE_PCM
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    r.initfp(io.BytesIO(raw))
    assert r.getsampwidth() == 2
    r.close()

def test_wave_read_initfp_truncated_fmt_s1_114_s0_191_s0_191_s0_191_s0_191():
    fmt_payload = b'\x01\x00'
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_truncated_sampwidth_s1_115_s0_192_s0_192_s0_192_s0_192():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_truncated_s1_116_s0_193_s0_193_s0_193_s0_193():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 4
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_odd_data_chunk_s1_117_s0_194_s0_194_s0_194_s0_194():
    data = b'\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=3, data=data)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    r.initfp(io.BytesIO(raw))
    assert r.readframes(3) == data
    r.close()

def test_wave_read_initfp_no_data_chunk_s1_118_s0_195_s0_195_s0_195_s0_195():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1) + struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    body = b'WAVE' + fmt_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='missing'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_empty_riff_s1_119_s0_196_s0_196_s0_196_s0_196():
    body = b'WAVE'
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='missing'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_data_before_fmt_direct_s1_120_s0_197_s0_197_s0_197_s0_197():
    data_payload = b'\x00\x00'
    data_chunk = b'data' + struct.pack('<L', len(data_payload)) + data_payload
    body = b'WAVE' + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='data chunk before fmt'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_unknown_format_direct_s1_121_s0_198_s0_198_s0_198_s0_198():
    raw = _make_wave_bytes_s1(fmt_tag=39321)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='unknown format'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_bad_sample_width_direct_s1_122_s0_199_s0_199_s0_199_s0_199():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1)
    fmt_payload += struct.pack('<H', 0)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='bad sample width'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_bad_nchannels_direct_s1_123_s0_200_s0_200_s0_200_s0_200():
    fmt_payload = struct.pack('<HHLLH', wave.WAVE_FORMAT_PCM, 0, 8000, 0, 0)
    fmt_payload += struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='bad # of channels'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_unknown_direct_s1_124_s0_201_s0_201_s0_201_s0_201():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 16
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='unknown extended format'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_pcm_direct_s1_125_s0_202_s0_202_s0_202_s0_202():
    extra = struct.pack('<HHL', 22, 16, 0) + wave.KSDATAFORMAT_SUBTYPE_PCM
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    r.initfp(io.BytesIO(raw))
    assert r.getsampwidth() == 2
    r.close()

def test_wave_read_initfp_truncated_fmt_direct_s1_126_s0_203_s0_203_s0_203_s0_203():
    fmt_payload = b'\x01\x00'
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_truncated_sampwidth_direct_s1_127_s0_204_s0_204_s0_204_s0_204():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_extensible_truncated_direct_s1_128_s0_205_s0_205_s0_205_s0_205():
    extra = struct.pack('<HHL', 22, 16, 0) + b'\x00' * 4
    raw = _make_wave_bytes_s1(fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, extra_fmt=extra)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(EOFError):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_odd_data_chunk_direct_s1_129_s0_206_s0_206_s0_206_s0_206():
    data = b'\x01\x02\x03'
    raw = _make_wave_bytes_s1(nchannels=1, sampwidth=1, framerate=8000, nframes=3, data=data)
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    r.initfp(io.BytesIO(raw))
    assert r.readframes(3) == data
    r.close()

def test_wave_read_initfp_no_data_chunk_direct_s1_130_s0_207_s0_207_s0_207_s0_207():
    fmt_payload = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1) + struct.pack('<H', 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_payload)) + fmt_payload
    body = b'WAVE' + fmt_chunk
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='missing'):
        r.initfp(io.BytesIO(raw))

def test_wave_read_initfp_empty_riff_direct_s1_131_s0_208_s0_208_s0_208_s0_208():
    body = b'WAVE'
    raw = b'RIFF' + struct.pack('<L', len(body)) + body
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._i_opened_the_file = None
    with pytest.raises(wave.Error, match='missing'):
        r.initfp(io.BytesIO(raw))
import io
import wave

def test_wave_write_close_closes_i_opened_the_file_s1_1_s0_209_s0_209_s0_209():

    class TrackingBytesIO(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False
            self.flush_called = False

        def close(self):
            self.close_called = True
            super().close()

        def flush(self):
            self.flush_called = True
            super().flush()
    f = TrackingBytesIO()
    w = wave.Wave_write(f)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x00' * 8)
    w._i_opened_the_file = f
    w.close()
    assert f.close_called, 'Wave_write.close must close the file it opened'
import io
import wave
import pytest

def test_wave_read_init_closes_opened_file_on_initfp_failure_s1_1_s0_210_s0_210():

    class TrackingBytesIO(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False

        def close(self):
            self.close_called = True
            super().close()
    f = TrackingBytesIO(b'not a wave file')
    import builtins
    real_open = builtins.open

    def fake_open(path, mode='r', *args, **kwargs):
        return f
    builtins.open = fake_open
    try:
        with pytest.raises(Exception):
            wave.Wave_read('dummy_path')
    finally:
        builtins.open = real_open
    assert f.close_called, 'Wave_read.__init__ must close the file it opened when initfp fails'

def test_wave_read_init_closes_local_f_when_i_opened_the_file_is_falsy_s1_2_s0_211_s0_211():

    class TrackingBytesIO(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False

        def close(self):
            self.close_called = True
            super().close()
    f = TrackingBytesIO(b'not a wave file')
    r = wave.Wave_read.__new__(wave.Wave_read)

    def bad_initfp(self, file):
        raise wave.Error('boom')
    r.initfp = bad_initfp.__get__(r, wave.Wave_read)

    class OtherFile:

        def __init__(self):
            self.close_called = False

        def close(self):
            self.close_called = True
    other = OtherFile()

    def bad_initfp2(self, file):
        self._i_opened_the_file = other
        raise wave.Error('boom')
    r2 = wave.Wave_read.__new__(wave.Wave_read)
    r2.initfp = bad_initfp2.__get__(r2, wave.Wave_read)
    import builtins
    real_open = builtins.open

    def fake_open(path, mode='r', *args, **kwargs):
        return f
    builtins.open = fake_open
    try:
        with pytest.raises(wave.Error):
            r2.__init__('dummy_path')
    finally:
        builtins.open = real_open
    assert f.close_called, 'Wave_read.__init__ must close the local file `f` on initfp failure'
    assert not other.close_called, 'Wave_read.__init__ must not close an unrelated _i_opened_the_file'
import io
import wave
import pytest

def test_wave_write_init_closes_local_f_when_i_opened_the_file_is_falsy_s1_1_s0_212():

    class TrackingBytesIO(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False

        def close(self):
            self.close_called = True
            super().close()
    f = TrackingBytesIO()

    class OtherFile:

        def __init__(self):
            self.close_called = False

        def close(self):
            self.close_called = True
    other = OtherFile()
    w = wave.Wave_write.__new__(wave.Wave_write)

    def bad_initfp(self, file):
        self._i_opened_the_file = other
        raise wave.Error('boom')
    w.initfp = bad_initfp.__get__(w, wave.Wave_write)
    import builtins
    real_open = builtins.open

    def fake_open(path, mode='r', *args, **kwargs):
        return f
    builtins.open = fake_open
    try:
        with pytest.raises(wave.Error):
            w.__init__('dummy_path')
    finally:
        builtins.open = real_open
    assert f.close_called, 'Wave_write.__init__ must close the local file `f` on initfp failure'
    assert not other.close_called, 'Wave_write.__init__ must not close an unrelated _i_opened_the_file'

# === Segment 1 ===
import io
import wave
import pytest

def test_wave_read_close_clears_i_opened_the_file_before_closing_s1_s1_1():

    class TrackingBytesIO(io.BytesIO):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_called = False
            self.observed_i_opened_the_file = 'unset'

        def close(self):
            self.close_called = True
            owner = getattr(self, '_owner_ref', None)
            if owner is not None:
                self.observed_i_opened_the_file = owner._i_opened_the_file
            super().close()
    f = TrackingBytesIO(b'RIFF\x00\x00\x00\x00WAVE')
    r = wave.Wave_read.__new__(wave.Wave_read)
    r._file = f
    r._i_opened_the_file = f
    f._owner_ref = r
    r.close()
    assert f.close_called, 'close() must call file.close()'
    assert r._i_opened_the_file is None, 'Wave_read.close must set _i_opened_the_file to None before closing the file'
    assert f.observed_i_opened_the_file is None, 'At the time file.close() runs, _i_opened_the_file must already be None'
