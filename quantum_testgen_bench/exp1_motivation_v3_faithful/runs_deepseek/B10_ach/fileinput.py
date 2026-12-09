# === Segment 0 ===
import io
import os
import sys
import gzip
import bz2
import pytest
import fileinput

@pytest.fixture(autouse=True)
def cleanup_state():
    """Ensure fileinput global state is reset between tests."""
    fileinput.close()
    yield
    fileinput.close()

@pytest.fixture
def sample_files(tmp_path):
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\nline3\n')
    f2 = tmp_path / 'b.txt'
    f2.write_text('alpha\nbeta\n')
    return [str(f1), str(f2)]

def test_input_returns_fileinput_instance_s0_1_s0_1_s0_1_s0_1_s0_1(sample_files):
    fi = fileinput.input(sample_files)
    assert isinstance(fi, fileinput.FileInput)
    assert fi is fileinput._state

def test_input_already_active_raises_s0_2_s0_2_s0_2_s0_2_s0_2(sample_files):
    fi = fileinput.input(sample_files)
    next(iter(fi))
    with pytest.raises(RuntimeError, match='input\\(\\) already active'):
        fileinput.input(sample_files)

def test_close_resets_state_s0_3_s0_3_s0_3_s0_3_s0_3(sample_files):
    fileinput.input(sample_files)
    fileinput.close()
    assert fileinput._state is None

def test_close_when_no_state_s0_4_s0_4_s0_4_s0_4_s0_4():
    fileinput.close()

def test_iterate_over_files_s0_5_s0_5_s0_5_s0_5_s0_5(sample_files):
    lines = list(fileinput.input(sample_files))
    assert lines == ['line1\n', 'line2\n', 'line3\n', 'alpha\n', 'beta\n']

def test_filename_lineno_filelineno_s0_6_s0_6_s0_6_s0_6_s0_6(sample_files):
    fi = fileinput.input(sample_files)
    it = iter(fi)
    next(it)
    assert fileinput.filename() == sample_files[0]
    assert fileinput.lineno() == 1
    assert fileinput.filelineno() == 1
    next(it)
    assert fileinput.lineno() == 2
    assert fileinput.filelineno() == 2
    next(it)
    next(it)
    assert fileinput.filename() == sample_files[1]
    assert fileinput.lineno() == 4
    assert fileinput.filelineno() == 1

def test_isfirstline_s0_7_s0_7_s0_7_s0_7_s0_7(sample_files):
    fi = fileinput.input(sample_files)
    it = iter(fi)
    next(it)
    assert fileinput.isfirstline() is True
    next(it)
    assert fileinput.isfirstline() is False
    next(it)
    next(it)
    assert fileinput.isfirstline() is True

def test_isstdin_false_for_files_s0_8_s0_8_s0_8_s0_8_s0_8(sample_files):
    fi = fileinput.input(sample_files)
    it = iter(fi)
    next(it)
    assert fileinput.isstdin() is False

def test_fileno_returns_int_s0_9_s0_9_s0_9_s0_9_s0_9(sample_files):
    fi = fileinput.input(sample_files)
    it = iter(fi)
    next(it)
    fd = fileinput.fileno()
    assert isinstance(fd, int)
    assert fd >= 0

def test_fileno_before_reading_s0_10_s0_10_s0_10_s0_10_s0_10(sample_files):
    fi = fileinput.input(sample_files)
    assert fi.fileno() == -1

def test_nextfile_skips_remaining_s0_11_s0_11_s0_11_s0_11_s0_11(sample_files):
    fi = fileinput.input(sample_files)
    it = iter(fi)
    first = next(it)
    assert first == 'line1\n'
    fileinput.nextfile()
    second = next(it)
    assert second == 'alpha\n'

def test_nextfile_no_active_raises_s0_12_s0_12_s0_12_s0_12_s0_12():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.nextfile()

def test_filename_no_active_raises_s0_13_s0_13_s0_13_s0_13_s0_13():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filename()

def test_lineno_no_active_raises_s0_14_s0_14_s0_14_s0_14_s0_14():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.lineno()

def test_filelineno_no_active_raises_s0_15_s0_15_s0_15_s0_15_s0_15():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filelineno()

def test_fileno_no_active_raises_s0_16_s0_16_s0_16_s0_16_s0_16():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.fileno()

def test_isfirstline_no_active_raises_s0_17_s0_17_s0_17_s0_17_s0_17():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isfirstline()

def test_isstdin_no_active_raises_s0_18_s0_18_s0_18_s0_18_s0_18():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isstdin()

def test_fileinput_string_filename_s0_19_s0_19_s0_19_s0_19_s0_19(tmp_path):
    f = tmp_path / 'single.txt'
    f.write_text('hello\n')
    fi = fileinput.FileInput(str(f))
    assert list(fi) == ['hello\n']

def test_fileinput_pathlike_filename_s0_20_s0_20_s0_20_s0_20_s0_20(tmp_path):
    f = tmp_path / 'pathlike.txt'
    f.write_text('world\n')
    fi = fileinput.FileInput(f)
    assert list(fi) == ['world\n']

def test_fileinput_default_stdin_s0_21_s0_21_s0_21_s0_21_s0_21(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    monkeypatch.setattr(sys, 'stdin', io.StringIO('stdin line\n'))
    fi = fileinput.FileInput()
    assert list(fi) == ['stdin line\n']

def test_fileinput_dash_means_stdin_s0_22_s0_22_s0_22_s0_22_s0_22(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('dash line\n'))
    fi = fileinput.FileInput(['-'])
    lines = list(fi)
    assert lines == ['dash line\n']

def test_fileinput_invalid_mode_s0_23_s0_23_s0_23_s0_23_s0_23(sample_files):
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        fileinput.FileInput(sample_files, mode='w')

def test_fileinput_openhook_not_callable_s0_24_s0_24_s0_24_s0_24_s0_24(sample_files):
    with pytest.raises(ValueError, match='openhook must be callable'):
        fileinput.FileInput(sample_files, openhook='not callable')

def test_fileinput_openhook_with_inplace_s0_25_s0_25_s0_25_s0_25_s0_25(sample_files):
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        fileinput.FileInput(sample_files, inplace=True, openhook=lambda f, m: open(f, m))

def test_fileinput_binary_mode_s0_26_s0_26_s0_26_s0_26_s0_26(tmp_path):
    f = tmp_path / 'bin.txt'
    f.write_bytes(b'abc\ndef\n')
    fi = fileinput.FileInput(str(f), mode='rb')
    assert list(fi) == [b'abc\n', b'def\n']

def test_fileinput_context_manager_s0_27_s0_27_s0_27_s0_27_s0_27(sample_files):
    with fileinput.FileInput(sample_files) as fi:
        lines = list(fi)
    assert lines == ['line1\n', 'line2\n', 'line3\n', 'alpha\n', 'beta\n']

def test_fileinput_readline_s0_28_s0_28_s0_28_s0_28_s0_28(sample_files):
    fi = fileinput.FileInput(sample_files)
    assert fi.readline() == 'line1\n'
    assert fi.readline() == 'line2\n'
    assert fi.readline() == 'line3\n'
    assert fi.readline() == 'alpha\n'
    assert fi.readline() == 'beta\n'
    assert fi.readline() == ''

def test_fileinput_close_s0_29_s0_29_s0_29_s0_29_s0_29(sample_files):
    fi = fileinput.FileInput(sample_files)
    next(iter(fi))
    fi.close()
    assert fi._files == ()

def test_fileinput_inplace_s0_30_s0_30_s0_30_s0_30_s0_30(tmp_path, capsys):
    f = tmp_path / 'inplace.txt'
    f.write_text('foo\nbar\n')
    fi = fileinput.FileInput(str(f), inplace=True)
    for line in fi:
        sys.stdout.write(line.upper())
    fi.close()
    assert f.read_text() == 'FOO\nBAR\n'

def test_fileinput_inplace_with_backup_s0_31_s0_31_s0_31_s0_31_s0_31(tmp_path):
    f = tmp_path / 'inplace2.txt'
    f.write_text('one\ntwo\n')
    fi = fileinput.FileInput(str(f), inplace=True, backup='.orig')
    for line in fi:
        sys.stdout.write(line.replace('o', '0'))
    fi.close()
    assert f.read_text() == '0ne\ntw0\n'
    backup = tmp_path / 'inplace2.txt.orig'
    assert backup.exists()
    assert backup.read_text() == 'one\ntwo\n'

def test_hook_compressed_plain_s0_32_s0_32_s0_32_s0_32_s0_32(tmp_path):
    f = tmp_path / 'plain.txt'
    f.write_text('plain content\n')
    stream = fileinput.hook_compressed(str(f), 'r')
    try:
        assert stream.read() == 'plain content\n'
    finally:
        stream.close()

def test_hook_compressed_gzip_s0_33_s0_33_s0_33_s0_33_s0_33(tmp_path):
    f = tmp_path / 'data.gz'
    with gzip.open(str(f), 'wt') as gz:
        gz.write('gzipped\n')
    stream = fileinput.hook_compressed(str(f), 'r')
    try:
        assert stream.read() == 'gzipped\n'
    finally:
        stream.close()

def test_hook_compressed_bz2_s0_34_s0_34_s0_34_s0_34_s0_34(tmp_path):
    f = tmp_path / 'data.bz2'
    with bz2.open(str(f), 'wt') as bz:
        bz.write('bzipped\n')
    stream = fileinput.hook_compressed(str(f), 'r')
    try:
        assert stream.read() == 'bzipped\n'
    finally:
        stream.close()

def test_hook_compressed_binary_gzip_s0_35_s0_35_s0_35_s0_35_s0_35(tmp_path):
    f = tmp_path / 'data2.gz'
    with gzip.open(str(f), 'wb') as gz:
        gz.write(b'binary gz\n')
    stream = fileinput.hook_compressed(str(f), 'rb')
    try:
        assert stream.read() == b'binary gz\n'
    finally:
        stream.close()

def test_hook_encoded_s0_36_s0_36_s0_36_s0_36_s0_36(tmp_path):
    f = tmp_path / 'encoded.txt'
    f.write_text('café\n', encoding='utf-8')
    hook = fileinput.hook_encoded('utf-8')
    stream = hook(str(f), 'r')
    try:
        assert stream.read() == 'café\n'
    finally:
        stream.close()

def test_hook_encoded_with_errors_s0_37_s0_37_s0_37_s0_37_s0_37(tmp_path):
    f = tmp_path / 'bad.txt'
    f.write_bytes(b'caf\xe9\n')
    hook = fileinput.hook_encoded('ascii', errors='replace')
    stream = hook(str(f), 'r')
    try:
        content = stream.read()
        assert 'caf' in content
    finally:
        stream.close()

def test_fileinput_with_openhook_s0_38_s0_38_s0_38_s0_38_s0_38(tmp_path):
    f = tmp_path / 'hooked.txt'
    f.write_text('hooked\n')
    calls = []

    def hook(filename, mode):
        calls.append((filename, mode))
        return open(filename, mode)
    fi = fileinput.FileInput(str(f), openhook=hook)
    assert list(fi) == ['hooked\n']
    assert calls == [(str(f), 'r')]

def test_fileinput_with_openhook_and_encoding_s0_39_s0_39_s0_39_s0_39_s0_39(tmp_path):
    f = tmp_path / 'hooked2.txt'
    f.write_text('héllo\n', encoding='utf-8')
    calls = []

    def hook(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return open(filename, mode, encoding=encoding, errors=errors)
    fi = fileinput.FileInput(str(f), openhook=hook, encoding='utf-8')
    assert list(fi) == ['héllo\n']
    assert calls[0][2] == 'utf-8'

def test_fileinput_empty_files_list_uses_stdin_s0_40_s0_40_s0_40_s0_40_s0_40(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('from stdin\n'))
    fi = fileinput.FileInput([])
    assert list(fi) == ['from stdin\n']

def test_fileinput_generic_alias_s0_41_s0_41_s0_41_s0_41_s0_41():
    alias = fileinput.FileInput[str]
    assert alias is not None

def test_fileinput_iter_returns_self_s0_42_s0_42_s0_42_s0_42_s0_42(sample_files):
    fi = fileinput.FileInput(sample_files)
    assert iter(fi) is fi

def test_fileinput_stop_iteration_s0_43_s0_43_s0_43_s0_43_s0_43(sample_files):
    fi = fileinput.FileInput(sample_files)
    it = iter(fi)
    for _ in range(5):
        next(it)
    with pytest.raises(StopIteration):
        next(it)
import io
import os
import sys
import gzip
import bz2
import pytest
import fileinput
from fileinput import FileInput, hook_compressed, hook_encoded

@pytest.fixture(autouse=True)
def _cleanup_state():
    yield
    try:
        fileinput.close()
    except Exception:
        pass

def _write(tmp_path, name, content, encoding='utf-8'):
    p = tmp_path / name
    p.write_text(content, encoding=encoding)
    return str(p)

def test_nextfile_without_active_input_raises_s1_1_s0_44_s0_44_s0_44_s0_44():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.nextfile()

def test_filename_without_active_input_raises_s1_2_s0_45_s0_45_s0_45_s0_45():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filename()

def test_lineno_without_active_input_raises_s1_3_s0_46_s0_46_s0_46_s0_46():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.lineno()

def test_filelineno_without_active_input_raises_s1_4_s0_47_s0_47_s0_47_s0_47():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filelineno()

def test_fileno_without_active_input_raises_s1_5_s0_48_s0_48_s0_48_s0_48():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.fileno()

def test_isfirstline_without_active_input_raises_s1_6_s0_49_s0_49_s0_49_s0_49():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isfirstline()

def test_isstdin_without_active_input_raises_s1_7_s0_50_s0_50_s0_50_s0_50():
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isstdin()

def test_close_without_active_input_is_noop_s1_8_s0_51_s0_51_s0_51_s0_51():
    fileinput.close()
    fileinput.close()

def test_input_twice_raises_runtime_error_s1_9_s0_52_s0_52_s0_52_s0_52(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = fileinput.input([p])
    try:
        next(fi)
        with pytest.raises(RuntimeError, match='already active'):
            fileinput.input([p])
    finally:
        fi.close()

def test_invalid_mode_raises_value_error_s1_10_s0_53_s0_53_s0_53_s0_53(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput([p], mode='w')

def test_inplace_with_openhook_raises_s1_11_s0_54_s0_54_s0_54_s0_54(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        FileInput([p], inplace=True, openhook=hook_encoded('utf-8'))

def test_non_callable_openhook_raises_s1_12_s0_55_s0_55_s0_55_s0_55(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    with pytest.raises(ValueError, match='openhook must be callable'):
        FileInput([p], openhook='not-callable')

def test_pathlike_single_file_s1_13_s0_56_s0_56_s0_56_s0_56(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('hello\n', encoding='utf-8')
    fi = FileInput(p)
    try:
        assert list(fi) == ['hello\n']
    finally:
        fi.close()

def test_string_single_file_s1_14_s0_57_s0_57_s0_57_s0_57(tmp_path):
    p = _write(tmp_path, 'a.txt', 'hello\n')
    fi = FileInput(p)
    try:
        assert list(fi) == ['hello\n']
    finally:
        fi.close()

def test_empty_files_tuple_defaults_to_stdin_s1_15_s0_58_s0_58_s0_58_s0_58(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput(())
    try:
        assert fi._files == ('-',)
    finally:
        fi.close()

def test_none_files_uses_argv_s1_16_s0_59_s0_59_s0_59_s0_59(monkeypatch, tmp_path):
    p = _write(tmp_path, 'a.txt', 'line\n')
    monkeypatch.setattr(sys, 'argv', ['prog', p])
    fi = FileInput()
    try:
        assert list(fi) == ['line\n']
    finally:
        fi.close()

def test_context_manager_closes_s1_17_s0_60_s0_60_s0_60_s0_60(tmp_path):
    p = _write(tmp_path, 'a.txt', 'a\nb\n')
    with FileInput([p]) as fi:
        assert list(fi) == ['a\n', 'b\n']
    assert fi._file is None

def test_iter_returns_self_s1_18_s0_61_s0_61_s0_61_s0_61(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = FileInput([p])
    try:
        assert iter(fi) is fi
    finally:
        fi.close()

def test_readline_returns_empty_at_end_s1_19_s0_62_s0_62_s0_62_s0_62(tmp_path):
    p = _write(tmp_path, 'a.txt', 'one\n')
    fi = FileInput([p])
    try:
        assert fi.readline() == 'one\n'
        assert fi.readline() == ''
    finally:
        fi.close()

def test_multiple_files_lineno_and_filelineno_s1_20_s0_63_s0_63_s0_63_s0_63(tmp_path):
    p1 = _write(tmp_path, 'a.txt', 'a1\na2\n')
    p2 = _write(tmp_path, 'b.txt', 'b1\n')
    fi = FileInput([p1, p2])
    try:
        lines = list(fi)
        assert lines == ['a1\n', 'a2\n', 'b1\n']
    finally:
        fi.close()

def test_isfirstline_and_isstdin_s1_21_s0_64_s0_64_s0_64_s0_64(tmp_path):
    p = _write(tmp_path, 'a.txt', 'first\nsecond\n')
    fi = FileInput([p])
    try:
        assert fi.isfirstline() is False
        fi.readline()
        assert fi.isfirstline() is True
        assert fi.isstdin() is False
        fi.readline()
        assert fi.isfirstline() is False
    finally:
        fi.close()

def test_fileno_returns_negative_when_no_file_s1_22_s0_65_s0_65_s0_65_s0_65():
    fi = FileInput([])
    try:
        assert fi.fileno() == -1
    finally:
        fi.close()

def test_fileno_returns_negative_for_stringio_s1_23_s0_66_s0_66_s0_66_s0_66():
    fi = FileInput([])
    try:
        fi._file = io.StringIO('x')
        assert fi.fileno() == -1
    finally:
        fi.close()

def test_nextfile_advances_to_next_file_s1_24_s0_67_s0_67_s0_67_s0_67(tmp_path):
    p1 = _write(tmp_path, 'a.txt', 'a1\na2\n')
    p2 = _write(tmp_path, 'b.txt', 'b1\n')
    fi = FileInput([p1, p2])
    try:
        assert fi.readline() == 'a1\n'
        fi.nextfile()
        assert fi.readline() == 'b1\n'
    finally:
        fi.close()

def test_nextfile_at_end_is_safe_s1_25_s0_68_s0_68_s0_68_s0_68(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = FileInput([p])
    try:
        list(fi)
        fi.nextfile()
        fi.nextfile()
    finally:
        fi.close()

def test_binary_mode_reads_bytes_s1_26_s0_69_s0_69_s0_69_s0_69(tmp_path):
    p = tmp_path / 'a.bin'
    p.write_bytes(b'abc\ndef\n')
    fi = FileInput([str(p)], mode='rb')
    try:
        assert list(fi) == [b'abc\n', b'def\n']
    finally:
        fi.close()

def test_binary_mode_empty_returns_bytes_s1_27_s0_70_s0_70_s0_70_s0_70(tmp_path):
    p = tmp_path / 'a.bin'
    p.write_bytes(b'')
    fi = FileInput([str(p)], mode='rb')
    try:
        assert fi.readline() == b''
    finally:
        fi.close()

def test_hook_encoded_used_s1_28_s0_71_s0_71_s0_71_s0_71(tmp_path):
    p = _write(tmp_path, 'a.txt', 'héllo\n', encoding='utf-8')
    fi = FileInput([p], openhook=hook_encoded('utf-8'))
    try:
        assert list(fi) == ['héllo\n']
    finally:
        fi.close()

def test_hook_encoded_with_errors_s1_29_s0_72_s0_72_s0_72_s0_72(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_bytes(b'caf\xe9\n')
    fi = FileInput([p], openhook=hook_encoded('ascii', errors='replace'))
    try:
        lines = list(fi)
        assert lines == ['caf�\n']
    finally:
        fi.close()

def test_hook_compressed_gzip_s1_30_s0_73_s0_73_s0_73_s0_73(tmp_path):
    p = tmp_path / 'a.txt.gz'
    with gzip.open(str(p), 'wt', encoding='utf-8') as f:
        f.write('gz line\n')
    fi = FileInput([str(p)], openhook=hook_compressed)
    try:
        assert list(fi) == ['gz line\n']
    finally:
        fi.close()

def test_hook_compressed_bz2_s1_31_s0_74_s0_74_s0_74_s0_74(tmp_path):
    p = tmp_path / 'a.txt.bz2'
    with bz2.open(str(p), 'wt', encoding='utf-8') as f:
        f.write('bz line\n')
    fi = FileInput([str(p)], openhook=hook_compressed)
    try:
        assert list(fi) == ['bz line\n']
    finally:
        fi.close()

def test_hook_compressed_plain_file_s1_32_s0_75_s0_75_s0_75_s0_75(tmp_path):
    p = _write(tmp_path, 'a.txt', 'plain\n')
    fi = FileInput([p], openhook=hook_compressed)
    try:
        assert list(fi) == ['plain\n']
    finally:
        fi.close()

def test_hook_compressed_binary_gzip_s1_33_s0_76_s0_76_s0_76_s0_76(tmp_path):
    p = tmp_path / 'a.bin.gz'
    with gzip.open(str(p), 'wb') as f:
        f.write(b'raw\n')
    fi = FileInput([str(p)], mode='rb', openhook=hook_compressed)
    try:
        assert list(fi) == [b'raw\n']
    finally:
        fi.close()

def test_inplace_writes_back_s1_34_s0_77_s0_77_s0_77_s0_77(tmp_path):
    p = _write(tmp_path, 'a.txt', 'one\ntwo\n')
    fi = FileInput([p], inplace=True)
    try:
        for line in fi:
            sys.stdout.write(line.upper())
    finally:
        fi.close()
    assert (tmp_path / 'a.txt').read_text(encoding='utf-8') == 'ONE\nTWO\n'

def test_inplace_with_backup_keeps_backup_s1_35_s0_78_s0_78_s0_78_s0_78(tmp_path):
    p = _write(tmp_path, 'a.txt', 'orig\n')
    fi = FileInput([p], inplace=True, backup='.orig')
    try:
        for line in fi:
            sys.stdout.write('new\n')
    finally:
        fi.close()
    assert (tmp_path / 'a.txt').read_text(encoding='utf-8') == 'new\n'
    assert (tmp_path / 'a.txt.orig').read_text(encoding='utf-8') == 'orig\n'

def test_inplace_restores_stdout_s1_36_s0_79_s0_79_s0_79_s0_79(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    original = sys.stdout
    fi = FileInput([p], inplace=True)
    try:
        for _ in fi:
            pass
    finally:
        fi.close()
    assert sys.stdout is original

def test_stdin_dash_s1_37_s0_80_s0_80_s0_80_s0_80(monkeypatch):
    fake = io.StringIO('stdin line\n')
    monkeypatch.setattr(sys, 'stdin', fake)
    fi = FileInput(['-'])
    try:
        line = fi.readline()
        assert line == 'stdin line\n'
        assert fi.isstdin() is True
    finally:
        fi.close()

def test_stdin_binary_dash_s1_38_s0_81_s0_81_s0_81_s0_81(monkeypatch):
    fake = io.BytesIO(b'bin line\n')
    monkeypatch.setattr(sys, 'stdin', fake)
    fi = FileInput(['-'], mode='rb')
    try:
        assert list(fi) == [b'bin line\n']
    finally:
        fi.close()

def test_encoding_argument_s1_39_s0_82_s0_82_s0_82_s0_82(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_bytes('héllo\n'.encode('latin-1'))
    fi = FileInput([str(p)], encoding='latin-1')
    try:
        assert list(fi) == ['héllo\n']
    finally:
        fi.close()

def test_errors_argument_s1_40_s0_83_s0_83_s0_83_s0_83(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_bytes(b'caf\xe9\n')
    fi = FileInput([str(p)], encoding='ascii', errors='replace')
    try:
        assert list(fi) == ['caf�\n']
    finally:
        fi.close()

def test_class_getitem_s1_41_s0_84_s0_84_s0_84_s0_84():
    alias = FileInput[str]
    assert alias is not None

def test_close_twice_s1_42_s0_85_s0_85_s0_85_s0_85(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = FileInput([p])
    fi.close()
    fi.close()

def test_close_clears_files_s1_43_s0_86_s0_86_s0_86_s0_86(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = FileInput([p])
    fi.close()
    assert fi._files == ()
import fileinput
import pytest

def test_write_mode_replace_count_s1_mutant_s1_1_s0_87_s0_87_s0_87():
    original_init = fileinput.FileInput.__init__
    import fileinput as fi_module
    orig_init = fi_module.FileInput.__init__

    def patched_init(self, files=None, inplace=False, backup='', *, mode='r', openhook=None, encoding=None, errors=None):
        if isinstance(files, str):
            files = (files,)
        import os
        if isinstance(files, os.PathLike):
            files = (os.fspath(files),)
        else:
            import sys
            if files is None:
                files = sys.argv[1:]
            if not files:
                files = ('-',)
            else:
                files = tuple(files)
        self._files = files
        self._inplace = inplace
        self._backup = backup
        self._savestdout = None
        self._output = None
        self._filename = None
        self._startlineno = 0
        self._filelineno = 0
        self._file = None
        self._isstdin = False
        self._backupfilename = None
        self._encoding = encoding
        self._errors = errors
        self._mode = mode
        raise NotImplementedError
    import inspect
    source = inspect.getsource(fileinput.FileInput.__init__)
    assert "mode.replace('r', 'w', 1)" not in source, 'Mutation detected: mode.replace should not have a count argument'
    assert "mode.replace('r', 'w')" in source, "Expected mode.replace('r', 'w') in source"
import io
import sys
import fileinput

def test_nextfile_closes_non_stdin_file_s1_1_s0_88_s0_88(monkeypatch, tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('line1\nline2\n')
    fake_stdin = io.StringIO('stdin line\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fi = fileinput.FileInput([str(p)])
    try:
        line = fi.readline()
        assert line == 'line1\n'
        assert fi.isstdin() is False
        real_file = fi._file
        assert real_file is not None
        assert not real_file.closed
        fi.nextfile()
        assert real_file.closed, 'nextfile() should close a non-stdin file, but it was left open'
    finally:
        fi.close()

def test_nextfile_does_not_close_stdin_s1_2_s0_89_s0_89(monkeypatch):
    fake_stdin = io.StringIO('stdin line\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fi = fileinput.FileInput(['-'])
    try:
        line = fi.readline()
        assert line == 'stdin line\n'
        assert fi.isstdin() is True
        fi.nextfile()
        assert not fake_stdin.closed, 'nextfile() should not close stdin, but it was closed'
    finally:
        fi.close()
import fileinput

def test_nextfile_preserves_falsy_return_value_s1_1_s0_90(monkeypatch):

    class FalsySentinel:

        def __bool__(self):
            return False
    sentinel = FalsySentinel()

    class FakeState:

        def nextfile(self):
            return sentinel
    monkeypatch.setattr(fileinput, '_state', FakeState())
    result = fileinput.nextfile()
    assert result is sentinel

# === Segment 1 ===
import fileinput

def test_fileno_preserves_negative_other_than_minus_one_s1_1(monkeypatch):

    class FakeState:

        def fileno(self):
            return -2
    monkeypatch.setattr(fileinput, '_state', FakeState())
    assert fileinput.fileno() == -2
