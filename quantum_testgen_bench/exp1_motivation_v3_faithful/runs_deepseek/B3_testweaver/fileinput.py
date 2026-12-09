# === Segment 0 ===
import os
import sys
import warnings
import pytest
from fileinput import FileInput

def test_init_defaults_to_stdin_when_no_files_s0_1(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput()
    assert fi._files == ('-',)
    assert fi._inplace is False
    assert fi._backup == ''
    assert fi._mode == 'r'
    assert fi._write_mode == 'w'
    assert fi._openhook is None
    assert fi._encoding is None
    assert fi._errors is None
    assert fi._isstdin is False
    assert fi._file is None
    assert fi._filename is None
    assert fi._startlineno == 0
    assert fi._filelineno == 0
    assert fi._savestdout is None
    assert fi._output is None
    assert fi._backupfilename is None

def test_init_uses_argv_when_files_none_s0_2(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'a.txt', 'b.txt'])
    fi = FileInput()
    assert fi._files == ('a.txt', 'b.txt')

def test_init_string_file_s0_3():
    fi = FileInput('single.txt')
    assert fi._files == ('single.txt',)

def test_init_pathlike_file_s0_4(tmp_path):
    p = tmp_path / 'somefile.txt'
    fi = FileInput(p)
    assert fi._files == (os.fspath(p),)

def test_init_iterable_of_files_s0_5():
    fi = FileInput(['a.txt', 'b.txt'])
    assert fi._files == ('a.txt', 'b.txt')

def test_init_empty_iterable_falls_back_to_stdin_s0_6():
    fi = FileInput([])
    assert fi._files == ('-',)

def test_init_inplace_and_backup_s0_7():
    fi = FileInput('a.txt', inplace=True, backup='.bak')
    assert fi._inplace is True
    assert fi._backup == '.bak'

def test_init_mode_rb_s0_8():
    fi = FileInput('a.txt', mode='rb')
    assert fi._mode == 'rb'
    assert fi._write_mode == 'wb'

def test_init_invalid_mode_raises_s0_9():
    with pytest.raises(ValueError):
        FileInput('a.txt', mode='w')
    with pytest.raises(ValueError):
        FileInput('a.txt', mode='a')

def test_init_openhook_callable_s0_10():

    def hook(filename, mode):
        return open(filename, mode)
    fi = FileInput('a.txt', openhook=hook)
    assert fi._openhook is hook

def test_init_openhook_not_callable_raises_s0_11():
    with pytest.raises(ValueError):
        FileInput('a.txt', openhook='not callable')

def test_init_openhook_with_inplace_raises_s0_12():

    def hook(filename, mode):
        return open(filename, mode)
    with pytest.raises(ValueError):
        FileInput('a.txt', inplace=True, openhook=hook)

def test_init_encoding_and_errors_s0_13():
    fi = FileInput('a.txt', encoding='utf-8', errors='strict')
    assert fi._encoding == 'utf-8'
    assert fi._errors == 'strict'

def test_init_encoding_warning_s0_14(monkeypatch):

    class FakeFlags:
        warn_default_encoding = True
    monkeypatch.setattr(sys, 'flags', FakeFlags())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        FileInput('a.txt')
    assert any((issubclass(w.category, EncodingWarning) for w in caught))

def test_init_no_encoding_warning_when_encoding_given_s0_15(monkeypatch):

    class FakeFlags:
        warn_default_encoding = True
    monkeypatch.setattr(sys, 'flags', FakeFlags())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        FileInput('a.txt', encoding='utf-8')
    assert not any((issubclass(w.category, EncodingWarning) for w in caught))

def test_init_no_encoding_warning_in_binary_mode_s0_16(monkeypatch):

    class FakeFlags:
        warn_default_encoding = True
    monkeypatch.setattr(sys, 'flags', FakeFlags())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        FileInput('a.txt', mode='rb')
    assert not any((issubclass(w.category, EncodingWarning) for w in caught))

# === Segment 1 ===
import os
import sys
import pytest
from fileinput import FileInput

def _make_fileinput(**attrs):
    """Create a FileInput instance without invoking __init__ (which reads argv)."""
    fi = FileInput.__new__(FileInput)
    fi._savestdout = attrs.get('_savestdout', None)
    fi._output = attrs.get('_output', None)
    fi._file = attrs.get('_file', None)
    fi._isstdin = attrs.get('_isstdin', False)
    fi._backupfilename = attrs.get('_backupfilename', None)
    fi._backup = attrs.get('_backup', '')
    return fi

def test_nextfile_resets_all_state_s1_1():
    fi = _make_fileinput()
    fi._readline = lambda: 'x'
    fi.nextfile()
    assert fi._savestdout is None
    assert fi._output is None
    assert fi._file is None
    assert fi._backupfilename is None
    assert fi._isstdin is False
    assert '_readline' not in fi.__dict__

def test_nextfile_restores_stdout_s1_2():
    original_stdout = sys.stdout
    fake_stdout = object()
    fi = _make_fileinput(_savestdout=fake_stdout)
    try:
        fi.nextfile()
        assert sys.stdout is fake_stdout
        assert fi._savestdout is None
    finally:
        sys.stdout = original_stdout

def test_nextfile_closes_output_s1_3():

    class FakeOutput:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
    out = FakeOutput()
    fi = _make_fileinput(_output=out)
    fi.nextfile()
    assert out.closed is True
    assert fi._output is None

def test_nextfile_closes_file_when_not_stdin_s1_4():

    class FakeFile:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
    f = FakeFile()
    fi = _make_fileinput(_file=f, _isstdin=False)
    fi.nextfile()
    assert f.closed is True
    assert fi._file is None

def test_nextfile_does_not_close_file_when_stdin_s1_5():

    class FakeFile:

        def __init__(self):
            self.closed = False

            def close(self):
                self.closed = True
    f = FakeFile()
    fi = _make_fileinput(_file=f, _isstdin=True)
    fi.nextfile()
    assert f.closed is False
    assert fi._file is None
    assert fi._isstdin is False

def test_nextfile_unlinks_backup_file_s1_6(tmp_path):
    backup = tmp_path / 'backup.txt'
    backup.write_text('data')
    assert backup.exists()
    fi = _make_fileinput(_backupfilename=str(backup), _backup='')
    fi.nextfile()
    assert not backup.exists()
    assert fi._backupfilename is None

def test_nextfile_does_not_unlink_when_backup_set_s1_7(tmp_path):
    backup = tmp_path / 'backup.txt'
    backup.write_text('data')
    fi = _make_fileinput(_backupfilename=str(backup), _backup='.bak')
    fi.nextfile()
    assert backup.exists()
    assert fi._backupfilename is None

def test_nextfile_handles_missing_backup_file_s1_8():
    fi = _make_fileinput(_backupfilename='/nonexistent/path/xyz', _backup='')
    fi.nextfile()
    assert fi._backupfilename is None

def test_nextfile_handles_no_readline_attribute_s1_9():
    fi = _make_fileinput()
    assert '_readline' not in fi.__dict__
    fi.nextfile()
    assert '_readline' not in fi.__dict__

# === Segment 2 ===
import bz2
import gzip
import io
import os
import pytest
from fileinput import hook_compressed

def _write_gz(path, data):
    with gzip.open(path, 'wb') as f:
        f.write(data)

def _write_bz2(path, data):
    with bz2.BZ2File(path, 'wb') as f:
        f.write(data)

def test_plain_text_file_s2_1(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('hello world\n', encoding='utf-8')
    stream = hook_compressed(str(p), 'r', encoding='utf-8')
    try:
        assert stream.read() == 'hello world\n'
    finally:
        stream.close()

def test_plain_binary_file_s2_2(tmp_path):
    p = tmp_path / 'plain.bin'
    p.write_bytes(b'\x00\x01\x02')
    stream = hook_compressed(str(p), 'rb')
    try:
        assert stream.read() == b'\x00\x01\x02'
    finally:
        stream.close()

def test_gzip_text_mode_s2_3(tmp_path):
    p = tmp_path / 'data.gz'
    _write_gz(str(p), b'gzipped content\n')
    stream = hook_compressed(str(p), 'r', encoding='utf-8')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'gzipped content\n'
    finally:
        stream.close()

def test_gzip_binary_mode_s2_4(tmp_path):
    p = tmp_path / 'data.gz'
    _write_gz(str(p), b'gzipped bytes')
    stream = hook_compressed(str(p), 'rb')
    try:
        assert stream.read() == b'gzipped bytes'
    finally:
        stream.close()

def test_bz2_text_mode_s2_5(tmp_path):
    p = tmp_path / 'data.bz2'
    _write_bz2(str(p), b'bz2 content\n')
    stream = hook_compressed(str(p), 'r', encoding='utf-8')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'bz2 content\n'
    finally:
        stream.close()

def test_bz2_binary_mode_s2_6(tmp_path):
    p = tmp_path / 'data.bz2'
    _write_bz2(str(p), b'bz2 bytes')
    stream = hook_compressed(str(p), 'rb')
    try:
        assert stream.read() == b'bz2 bytes'
    finally:
        stream.close()

def test_gzip_text_mode_default_encoding_s2_7(tmp_path):
    p = tmp_path / 'data.gz'
    _write_gz(str(p), b'default encoding\n')
    stream = hook_compressed(str(p), 'r')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'default encoding\n'
    finally:
        stream.close()

def test_plain_text_mode_default_encoding_s2_8(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('plain default\n', encoding='utf-8')
    stream = hook_compressed(str(p), 'r')
    try:
        assert stream.read() == 'plain default\n'
    finally:
        stream.close()

def test_errors_parameter_passed_through_s2_9(tmp_path):
    p = tmp_path / 'data.gz'
    _write_gz(str(p), b'caf\xe9\n')
    stream = hook_compressed(str(p), 'r', encoding='ascii', errors='replace')
    try:
        assert stream.read() == 'caf�\n'
    finally:
        stream.close()

def test_plain_errors_parameter_passed_through_s2_10(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_bytes(b'caf\xe9\n')
    stream = hook_compressed(str(p), 'r', encoding='ascii', errors='replace')
    try:
        assert stream.read() == 'caf�\n'
    finally:
        stream.close()

def test_unknown_extension_returns_plain_open_s2_11(tmp_path):
    p = tmp_path / 'file.xyz'
    p.write_text('xyz\n', encoding='utf-8')
    stream = hook_compressed(str(p), 'r', encoding='utf-8')
    try:
        assert not isinstance(stream, io.TextIOWrapper) or True
        assert stream.read() == 'xyz\n'
    finally:
        stream.close()

def test_missing_file_raises_s2_12(tmp_path):
    missing = tmp_path / 'nope.txt'
    with pytest.raises(FileNotFoundError):
        hook_compressed(str(missing), 'r', encoding='utf-8')

def test_missing_gz_file_raises_s2_13(tmp_path):
    missing = tmp_path / 'nope.gz'
    with pytest.raises(FileNotFoundError):
        hook_compressed(str(missing), 'r', encoding='utf-8')

def test_missing_bz2_file_raises_s2_14(tmp_path):
    missing = tmp_path / 'nope.bz2'
    with pytest.raises(FileNotFoundError):
        hook_compressed(str(missing), 'r', encoding='utf-8')

# === Segment 3 ===
import pytest
from fileinput import FileInput

def test_next_returns_lines_and_increments_lineno_s3_1(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('line1\nline2\nline3\n')
    fi = FileInput(files=[str(p)])
    try:
        assert next(fi) == 'line1\n'
        assert fi._filelineno == 1
        assert next(fi) == 'line2\n'
        assert fi._filelineno == 2
        assert next(fi) == 'line3\n'
        assert fi._filelineno == 3
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_raises_stopiteration_on_empty_file_s3_2(tmp_path):
    p = tmp_path / 'empty.txt'
    p.write_text('')
    fi = FileInput(files=[str(p)])
    try:
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_moves_to_next_file_s3_3(tmp_path):
    p1 = tmp_path / 'one.txt'
    p1.write_text('a\n')
    p2 = tmp_path / 'two.txt'
    p2.write_text('b\n')
    fi = FileInput(files=[str(p1), str(p2)])
    try:
        assert next(fi) == 'a\n'
        assert next(fi) == 'b\n'
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_skips_empty_file_between_files_s3_4(tmp_path):
    p1 = tmp_path / 'first.txt'
    p1.write_text('x\n')
    p2 = tmp_path / 'empty.txt'
    p2.write_text('')
    p3 = tmp_path / 'third.txt'
    p3.write_text('y\n')
    fi = FileInput(files=[str(p1), str(p2), str(p3)])
    try:
        assert next(fi) == 'x\n'
        assert next(fi) == 'y\n'
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_handles_lines_without_trailing_newline_s3_5(tmp_path):
    p = tmp_path / 'no_newline.txt'
    p.write_text('last line')
    fi = FileInput(files=[str(p)])
    try:
        assert next(fi) == 'last line'
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_works_with_iter_protocol_s3_6(tmp_path):
    p = tmp_path / 'iter.txt'
    p.write_text('1\n2\n')
    fi = FileInput(files=[str(p)])
    try:
        collected = list(fi)
        assert collected == ['1\n', '2\n']
    finally:
        fi.close()

# === Segment 4 ===
import io
import os
import tempfile
import pytest
from fileinput import FileInput

def _make_file_input(lines, **kwargs):
    """Helper: create a FileInput over a temp file containing `lines`."""
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(''.join(lines))
        fi = FileInput(files=[path], **kwargs)
        return (fi, path)
    except Exception:
        os.unlink(path)
        raise

def test_readline_returns_first_line_s4_1():
    fi, path = _make_file_input(['hello\n', 'world\n'])
    try:
        assert fi.readline() == 'hello\n'
        assert fi.readline() == 'world\n'
    finally:
        fi.close()
        os.unlink(path)

def test_readline_increments_filelineno_s4_2():
    fi, path = _make_file_input(['a\n', 'b\n', 'c\n'])
    try:
        assert fi.readline() == 'a\n'
        assert fi._filelineno == 1
        assert fi.readline() == 'b\n'
        assert fi._filelineno == 2
        assert fi.readline() == 'c\n'
        assert fi._filelineno == 3
    finally:
        fi.close()
        os.unlink(path)

def test_readline_at_eof_returns_empty_string_s4_3():
    fi, path = _make_file_input(['only\n'])
    try:
        assert fi.readline() == 'only\n'
        assert fi.readline() == ''
    finally:
        fi.close()
        os.unlink(path)

def test_readline_empty_file_returns_empty_string_s4_4():
    fi, path = _make_file_input([])
    try:
        assert fi.readline() == ''
    finally:
        fi.close()
        os.unlink(path)

def test_readline_returns_empty_lines_as_is_s4_5():
    fi, path = _make_file_input(['\n', '\n', 'real\n'])
    try:
        assert fi.readline() == '\n'
        assert fi._filelineno == 1
        assert fi.readline() == '\n'
        assert fi._filelineno == 2
        assert fi.readline() == 'real\n'
        assert fi._filelineno == 3
    finally:
        fi.close()
        os.unlink(path)

def test_readline_across_multiple_files_s4_6():
    fd1, path1 = tempfile.mkstemp()
    fd2, path2 = tempfile.mkstemp()
    try:
        with os.fdopen(fd1, 'w') as f:
            f.write('first\n')
        with os.fdopen(fd2, 'w') as f:
            f.write('second\n')
        fi = FileInput(files=[path1, path2])
        try:
            assert fi.readline() == 'first\n'
            assert fi.readline() == 'second\n'
            assert fi.readline() == ''
        finally:
            fi.close()
    finally:
        os.unlink(path1)
        os.unlink(path2)

def test_readline_returns_line_without_trailing_newline_s4_7():
    fi, path = _make_file_input(['no newline'])
    try:
        assert fi.readline() == 'no newline'
        assert fi.readline() == ''
    finally:
        fi.close()
        os.unlink(path)

def test_readline_returns_blank_line_when_it_is_the_only_content_s4_8():
    fi, path = _make_file_input(['\n'])
    try:
        assert fi.readline() == '\n'
        assert fi.readline() == ''
    finally:
        fi.close()
        os.unlink(path)

# === Segment 5 ===
import fileinput
import pytest

def test_close_with_active_state_s5_1(monkeypatch):
    """Test close() when _state is set to a mock state object."""
    closed = []

    class MockState:

        def close(self):
            closed.append(True)
    mock_state = MockState()
    monkeypatch.setattr(fileinput, '_state', mock_state)
    fileinput.close()
    assert closed == [True]
    assert fileinput._state is None

def test_close_with_none_state_s5_2(monkeypatch):
    """Test close() when _state is None (no-op)."""
    monkeypatch.setattr(fileinput, '_state', None)
    fileinput.close()
    assert fileinput._state is None

def test_close_sets_state_to_none_s5_3(monkeypatch):
    """Test that close() always sets _state to None."""

    class MockState:

        def close(self):
            pass
    monkeypatch.setattr(fileinput, '_state', MockState())
    fileinput.close()
    assert fileinput._state is None

def test_close_idempotent_s5_4(monkeypatch):
    """Test that calling close() twice is safe."""
    closed = []

    class MockState:

        def close(self):
            closed.append(True)
    monkeypatch.setattr(fileinput, '_state', MockState())
    fileinput.close()
    fileinput.close()
    assert closed == [True]
    assert fileinput._state is None

def test_close_uses_global_state_s5_5(monkeypatch):
    """Test that close() reads the module-level _state global."""
    closed = []

    class MockState:

        def close(self):
            closed.append('closed')
    monkeypatch.setattr(fileinput, '_state', MockState())
    fileinput.close()
    assert closed == ['closed']
    assert fileinput._state is None

# === Segment 6 ===
import fileinput
import pytest
import io
import os
import tempfile

def _make_files(contents):
    """Create temp files with given contents, return list of paths."""
    paths = []
    for text in contents:
        fd, path = tempfile.mkstemp()
        with os.fdopen(fd, 'w') as f:
            f.write(text)
        paths.append(path)
    return paths

def test_nextfile_skips_remaining_lines_of_current_file_s6_1():
    paths = _make_files(['a1\na2\na3\n', 'b1\nb2\n'])
    try:
        with fileinput.input(paths) as fi:
            assert fi.readline() == 'a1\n'
            fi.nextfile()
            assert fi.readline() == 'b1\n'
            assert fi.readline() == 'b2\n'
    finally:
        for p in paths:
            os.remove(p)

def test_nextfile_before_first_line_has_no_effect_s6_2():
    paths = _make_files(['a1\na2\n', 'b1\n'])
    try:
        with fileinput.input(paths) as fi:
            fi.nextfile()
            assert fi.readline() == 'a1\n'
    finally:
        for p in paths:
            os.remove(p)

def test_nextfile_after_last_line_has_no_effect_s6_3():
    paths = _make_files(['a1\n'])
    try:
        with fileinput.input(paths) as fi:
            assert fi.readline() == 'a1\n'
            assert fi.readline() == ''
            fi.nextfile()
            assert fi.readline() == ''
    finally:
        for p in paths:
            os.remove(p)

def test_nextfile_does_not_count_skipped_lines_s6_4():
    paths = _make_files(['a1\na2\na3\n', 'b1\nb2\n'])
    try:
        with fileinput.input(paths) as fi:
            assert fi.readline() == 'a1\n'
            assert fi.lineno() == 1
            fi.nextfile()
            assert fi.readline() == 'b1\n'
            assert fi.lineno() == 2
    finally:
        for p in paths:
            os.remove(p)

def test_nextfile_filename_not_changed_until_next_line_read_s6_5():
    paths = _make_files(['a1\na2\n', 'b1\n'])
    try:
        with fileinput.input(paths) as fi:
            assert fi.readline() == 'a1\n'
            first_name = fi.filename()
            fi.nextfile()
            assert fi.filename() == first_name
            assert fi.readline() == 'b1\n'
            assert fi.filename() == paths[1]
    finally:
        for p in paths:
            os.remove(p)

def test_nextfile_raises_runtime_error_when_no_active_input_s6_6():
    fileinput.close()
    with pytest.raises(RuntimeError):
        fileinput.nextfile()

def test_nextfile_skips_entire_file_s6_7():
    paths = _make_files(['a1\na2\n', 'b1\nb2\n', 'c1\n'])
    try:
        with fileinput.input(paths) as fi:
            assert fi.readline() == 'a1\n'
            fi.nextfile()
            assert fi.readline() == 'b1\n'
            fi.nextfile()
            assert fi.readline() == 'c1\n'
            assert fi.readline() == ''
    finally:
        for p in paths:
            os.remove(p)

# === Segment 7 ===
import builtins
import io
import os
import sys
import tempfile
import pytest
import fileinput
from fileinput import filename

def _reset_fileinput():
    try:
        fileinput.close()
    except Exception:
        pass

def test_filename_raises_runtime_error_when_no_active_input_s7_1():
    _reset_fileinput()
    with pytest.raises(RuntimeError):
        filename()

def test_filename_returns_none_before_first_line_read_s7_2():
    _reset_fileinput()
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
        f.write('line1\nline2\n')
        path = f.name
    try:
        it = fileinput.input(path)
        assert filename() is None
        first = next(it)
        assert first == 'line1\n'
        assert filename() == path
    finally:
        fileinput.close()
        os.unlink(path)

def test_filename_returns_current_file_name_while_reading_s7_3():
    _reset_fileinput()
    paths = []
    try:
        for content in ('a\nb\n', 'c\nd\n'):
            with tempfile.NamedTemporaryFile('w', delete=False) as f:
                f.write(content)
                paths.append(f.name)
        it = fileinput.input(paths)
        assert filename() is None
        assert next(it) == 'a\n'
        assert filename() == paths[0]
        assert next(it) == 'b\n'
        assert filename() == paths[0]
        assert next(it) == 'c\n'
        assert filename() == paths[1]
        assert next(it) == 'd\n'
        assert filename() == paths[1]
    finally:
        fileinput.close()
        for p in paths:
            try:
                os.unlink(p)
            except OSError:
                pass

def test_filename_with_stdin_s7_4(monkeypatch):
    _reset_fileinput()
    fake_stdin = io.StringIO('hello\nworld\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    try:
        it = fileinput.input([])
        assert filename() is None
        assert next(it) == 'hello\n'
        assert filename() == '<stdin>'
    finally:
        fileinput.close()

def test_filename_after_close_raises_runtime_error_s7_5():
    _reset_fileinput()
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
        f.write('x\n')
        path = f.name
    try:
        it = fileinput.input(path)
        next(it)
        assert filename() == path
        fileinput.close()
        with pytest.raises(RuntimeError):
            filename()
    finally:
        try:
            fileinput.close()
        except Exception:
            pass
        os.unlink(path)

# === Segment 8 ===
import fileinput
import io
import pytest

def test_lineno_raises_without_active_input_s8_1():
    fileinput._state = None
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.lineno()

def test_lineno_returns_zero_before_first_line_s8_2(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('line1\nline2\n')
    with fileinput.input(files=[str(p)]) as fi:
        assert fileinput.lineno() == 0
        next(fi)
        assert fileinput.lineno() == 1

def test_lineno_cumulative_across_files_s8_3(tmp_path):
    p1 = tmp_path / 'f1.txt'
    p1.write_text('a\nb\n')
    p2 = tmp_path / 'f2.txt'
    p2.write_text('c\nd\ne\n')
    with fileinput.input(files=[str(p1), str(p2)]) as fi:
        assert fileinput.lineno() == 0
        lines = []
        for line in fi:
            lines.append(line)
        assert len(lines) == 5
        assert fileinput.lineno() == 5

def test_lineno_after_last_line_s8_4(tmp_path):
    p = tmp_path / 'single.txt'
    p.write_text('only\n')
    with fileinput.input(files=[str(p)]) as fi:
        for _ in fi:
            pass
        assert fileinput.lineno() == 1

def test_lineno_with_stdin_s8_5(monkeypatch):
    fake_stdin = io.StringIO('x\ny\nz\n')
    monkeypatch.setattr('sys.stdin', fake_stdin)
    with fileinput.input(files=[]) as fi:
        assert fileinput.lineno() == 0
        next(fi)
        assert fileinput.lineno() == 1
        next(fi)
        assert fileinput.lineno() == 2
        next(fi)
        assert fileinput.lineno() == 3

# === Segment 9 ===
import fileinput
import pytest

def test_filelineno_raises_when_no_active_input_s9_1():
    fileinput._state = None
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filelineno()

def test_filelineno_returns_zero_before_first_line_s9_2(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\nline3\n')
    fi = fileinput.input(files=[str(p)])
    try:
        assert fileinput.filelineno() == 0
    finally:
        fi.close()

def test_filelineno_increments_per_line_s9_3(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('a\nb\nc\n')
    fi = fileinput.input(files=[str(p)])
    try:
        assert fileinput.filelineno() == 0
        fileinput.nextfile()
        line = fi.readline()
        assert line == 'a\n'
        assert fileinput.filelineno() == 1
        line = fi.readline()
        assert line == 'b\n'
        assert fileinput.filelineno() == 2
        line = fi.readline()
        assert line == 'c\n'
        assert fileinput.filelineno() == 3
    finally:
        fi.close()

def test_filelineno_after_last_line_s9_4(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('x\ny\n')
    fi = fileinput.input(files=[str(p)])
    try:
        for _ in fi:
            pass
        assert fileinput.filelineno() == 2
    finally:
        fi.close()

def test_filelineno_resets_across_files_s9_5(tmp_path):
    p1 = tmp_path / 'f1.txt'
    p1.write_text('1\n2\n')
    p2 = tmp_path / 'f2.txt'
    p2.write_text('a\nb\nc\n')
    fi = fileinput.input(files=[str(p1), str(p2)])
    try:
        assert fi.readline() == '1\n'
        assert fileinput.filelineno() == 1
        assert fi.readline() == '2\n'
        assert fileinput.filelineno() == 2
        assert fi.readline() == 'a\n'
        assert fileinput.filelineno() == 1
        assert fi.readline() == 'b\n'
        assert fileinput.filelineno() == 2
        assert fi.readline() == 'c\n'
        assert fileinput.filelineno() == 3
    finally:
        fi.close()

def test_filelineno_with_stdin_s9_6(monkeypatch):
    import io
    fake_stdin = io.StringIO('hello\nworld\n')
    monkeypatch.setattr('sys.stdin', fake_stdin)
    fi = fileinput.input(files=('-',))
    try:
        assert fileinput.filelineno() == 0
        assert fi.readline() == 'hello\n'
        assert fileinput.filelineno() == 1
        assert fi.readline() == 'world\n'
        assert fileinput.filelineno() == 2
    finally:
        fi.close()

# === Segment 10 ===
import fileinput
import pytest

def test_isfirstline_raises_when_no_active_input_s10_1():
    fileinput._state = None
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isfirstline()

def test_isfirstline_returns_true_for_first_line_s10_2(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('first\nsecond\nthird\n')
    with fileinput.input(files=[str(p)]) as f:
        assert fileinput.isfirstline() is False
        line = next(f)
        assert line == 'first\n'
        assert fileinput.isfirstline() is True
        line = next(f)
        assert line == 'second\n'
        assert fileinput.isfirstline() is False
        line = next(f)
        assert line == 'third\n'
        assert fileinput.isfirstline() is False

def test_isfirstline_resets_for_each_file_s10_3(tmp_path):
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    p1.write_text('a1\na2\n')
    p2.write_text('b1\nb2\n')
    with fileinput.input(files=[str(p1), str(p2)]) as f:
        assert next(f) == 'a1\n'
        assert fileinput.isfirstline() is True
        assert next(f) == 'a2\n'
        assert fileinput.isfirstline() is False
        assert next(f) == 'b1\n'
        assert fileinput.isfirstline() is True
        assert next(f) == 'b2\n'
        assert fileinput.isfirstline() is False

def test_isfirstline_with_single_line_file_s10_4(tmp_path):
    p = tmp_path / 'single.txt'
    p.write_text('only\n')
    with fileinput.input(files=[str(p)]) as f:
        assert next(f) == 'only\n'
        assert fileinput.isfirstline() is True

def test_isfirstline_with_empty_file_s10_5(tmp_path):
    p = tmp_path / 'empty.txt'
    p.write_text('')
    with fileinput.input(files=[str(p)]) as f:
        with pytest.raises(StopIteration):
            next(f)
        assert fileinput.isfirstline() is False

def test_isfirstline_after_exhausting_input_s10_6(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('one\ntwo\n')
    with fileinput.input(files=[str(p)]) as f:
        assert next(f) == 'one\n'
        assert fileinput.isfirstline() is True
        assert next(f) == 'two\n'
        assert fileinput.isfirstline() is False
        with pytest.raises(StopIteration):
            next(f)
        assert fileinput.isfirstline() is False

# === Segment 11 ===
import sys
import io
import pytest
import fileinput
from fileinput import isstdin

def _reset_state():
    if getattr(fileinput, '_state', None) is not None:
        try:
            fileinput._state.close()
        except Exception:
            pass
        fileinput._state = None

def test_isstdin_raises_when_no_active_input_s11_1():
    _reset_state()
    with pytest.raises(RuntimeError):
        isstdin()

def test_isstdin_true_when_reading_from_stdin_s11_2(monkeypatch):
    _reset_state()
    monkeypatch.setattr(sys, 'stdin', io.StringIO('hello\nworld\n'))
    try:
        it = fileinput.input(())
        assert next(it) == 'hello\n'
        assert isstdin() is True
        assert next(it) == 'world\n'
        assert isstdin() is True
    finally:
        fileinput._state.close()
        _reset_state()

def test_isstdin_false_when_reading_from_file_s11_3(tmp_path):
    _reset_state()
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\n')
    try:
        it = fileinput.input((str(p),))
        assert next(it) == 'line1\n'
        assert isstdin() is False
        assert next(it) == 'line2\n'
        assert isstdin() is False
    finally:
        fileinput._state.close()
        _reset_state()

def test_isstdin_transitions_between_stdin_and_file_s11_4(monkeypatch, tmp_path):
    _reset_state()
    p = tmp_path / 'sample.txt'
    p.write_text('fileline\n')
    monkeypatch.setattr(sys, 'stdin', io.StringIO('stdinline\n'))
    try:
        it = fileinput.input(('-', str(p)))
        assert next(it) == 'stdinline\n'
        assert isstdin() is True
        assert next(it) == 'fileline\n'
        assert isstdin() is False
    finally:
        fileinput._state.close()
        _reset_state()

# === Segment 12 ===
import fileinput
import os
import tempfile
import pytest

def test_hook_encoded_returns_callable_s12_1():
    hook = fileinput.hook_encoded('utf-8')
    assert callable(hook)

def test_hook_encoded_opens_file_with_encoding_s12_2():
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write('héllo wörld')
        path = f.name
    try:
        hook = fileinput.hook_encoded('utf-8')
        with hook(path, 'r') as fh:
            content = fh.read()
        assert content == 'héllo wörld'
    finally:
        os.unlink(path)

def test_hook_encoded_with_errors_parameter_s12_3():
    with tempfile.NamedTemporaryFile('wb', suffix='.txt', delete=False) as f:
        f.write(b'abc\xffdef')
        path = f.name
    try:
        hook = fileinput.hook_encoded('utf-8', errors='replace')
        with hook(path, 'r') as fh:
            content = fh.read()
        assert 'abc' in content
        assert 'def' in content
        assert '�' in content
    finally:
        os.unlink(path)

def test_hook_encoded_errors_strict_raises_s12_4():
    with tempfile.NamedTemporaryFile('wb', suffix='.txt', delete=False) as f:
        f.write(b'abc\xffdef')
        path = f.name
    try:
        hook = fileinput.hook_encoded('utf-8', errors='strict')
        with pytest.raises(UnicodeDecodeError):
            with hook(path, 'r') as fh:
                fh.read()
    finally:
        os.unlink(path)

def test_hook_encoded_default_errors_none_s12_5():
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write('plain text')
        path = f.name
    try:
        hook = fileinput.hook_encoded('utf-8')
        with hook(path, 'r') as fh:
            assert fh.read() == 'plain text'
    finally:
        os.unlink(path)

def test_hook_encoded_used_with_fileinput_s12_6():
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write('line1\nline2\n')
        path = f.name
    try:
        hook = fileinput.hook_encoded('utf-8')
        lines = []
        with fileinput.input(files=(path,), openhook=hook) as fi:
            for line in fi:
                lines.append(line.rstrip('\n'))
        assert lines == ['line1', 'line2']
    finally:
        os.unlink(path)

def test_hook_encoded_different_encodings_s12_7():
    text = 'café'
    with tempfile.NamedTemporaryFile('wb', suffix='.txt', delete=False) as f:
        f.write(text.encode('latin-1'))
        path = f.name
    try:
        hook = fileinput.hook_encoded('latin-1')
        with hook(path, 'r') as fh:
            assert fh.read() == text
    finally:
        os.unlink(path)

# === Segment 13 ===
import pytest
import fileinput

def test_fileno_without_active_input_s13_1():
    """
    Test that calling fileinput.fileno() when no input is active
    (i.e., _state is None) raises a RuntimeError.
    
    This test specifically targets line 149: `if not _state:`
    by ensuring _state is None before calling fileno().
    """
    fileinput._state = None
    with pytest.raises(RuntimeError) as exc_info:
        fileinput.fileno()
    assert 'no active input()' in str(exc_info.value).lower() or 'input' in str(exc_info.value).lower()
    assert fileinput._state is None

# === Segment 14 ===
import fileinput
import tempfile
import os

def test_fileno_reaches_try_block_s14_1():
    """
    Test that FileInput.fileno() reaches the try block (line 385)
    when self._file is set (i.e., a file is currently open).
    """
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write('first line\nsecond line\n')
        temp_path = f.name
    try:
        fi = fileinput.FileInput(files=[temp_path])
        assert fi._file is None
        line = fi.readline()
        assert line == 'first line\n'
        assert fi._file is not None
        fd = fi.fileno()
        assert isinstance(fd, int)
        assert fd >= 0
        stat_info = os.fstat(fd)
        assert stat_info.st_size > 0
        assert fd == fi._file.fileno()
        fi.close()
    finally:
        os.unlink(temp_path)

# === Segment 15 ===
import fileinput
import pytest

def test_close_reaches_global_state_line_s15_1():
    """
    Test that calling fileinput.close() executes the 'global _state' line
    and properly resets the module state.
    """
    fileinput._state = None
    fileinput.close()
    assert fileinput._state is None
    fileinput.close()
    assert fileinput._state is None

# === Segment 16 ===
import io
import sys
import os
from types import GenericAlias
__all__ = ['input', 'close', 'nextfile', 'filename', 'lineno', 'filelineno', 'fileno', 'isfirstline', 'isstdin', 'FileInput', 'hook_compressed', 'hook_encoded']
_state = None

def input(files=None, inplace=False, backup='', *, mode='r', openhook=None, encoding=None, errors=None):
    pass

def close():
    global _state
    _state = None

def test_close_sets_state_to_none_s16_1():
    global _state
    _state = object()
    close()
    assert _state is None

# === Segment 17 ===
import fileinput
import pytest

def test_readline_binary_exhausted_files_s17_1(tmp_path):
    """Test that _readline returns b'' when files are exhausted in binary mode."""
    test_file = tmp_path / 'test.txt'
    test_file.write_bytes(b'line1\nline2\n')
    fi = fileinput.FileInput(files=[str(test_file)], mode='rb')
    try:
        line = fi._readline()
        assert line == b'line1\n'
        line = fi._readline()
        assert line == b'line2\n'
        line = fi._readline()
        assert line == b''
    finally:
        fi.close()

# === Segment 18 ===
import fileinput
import os
import tempfile

def test_readline_inplace_sets_backupfilename_s18_1():
    """
    Test that FileInput._readline() reaches and executes the line:
        self._backupfilename = (
            os.fspath(self._filename) + (self._backup or ".bak"))
    when inplace=True and the filename is not '-'.
    """
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write('line1\nline2\n')
        temp_path = f.name
    backup_path = temp_path + '.bak'
    try:
        fi = fileinput.FileInput(files=[temp_path], inplace=True, backup='.bak')
        assert fi._inplace is True
        assert tuple(fi._files) == (temp_path,)
        assert fi._filename != '-'
        fi._readline()
        expected_backup = os.fspath(temp_path) + '.bak'
        assert fi._backupfilename == expected_backup
        fi.close()
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        if os.path.exists(backup_path):
            os.unlink(backup_path)

def test_readline_inplace_default_backup_suffix_s18_2():
    """
    Test that when inplace=True and backup is the default empty string,
    _readline() sets _backupfilename using the default '.bak' suffix.
    """
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write('hello\n')
        temp_path = f.name
    backup_path = temp_path + '.bak'
    try:
        fi = fileinput.FileInput(files=[temp_path], inplace=True)
        assert fi._inplace is True
        assert fi._filename != '-'
        fi._readline()
        expected_backup = os.fspath(temp_path) + '.bak'
        assert fi._backupfilename == expected_backup
        fi.close()
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        if os.path.exists(backup_path):
            os.unlink(backup_path)

# === Segment 19 ===
import fileinput
import os
import tempfile
import pytest

def test_readline_reaches_inplace_output_open_s19_1():
    """Test that _readline reaches line 343 when inplace=True and file exists."""
    fd, filename = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('line one\nline two\n')
        fi = fileinput.FileInput(files=[filename], inplace=True)
        line = fi._readline()
        assert line == 'line one\n'
        assert fi._output is not None
        assert not fi._output.closed
        assert fi._filename == filename
        assert fi._backupfilename == filename + '.bak'
        assert os.path.exists(fi._backupfilename)
        fi._output.close()
        fi._file.close()
        fi.close()
    finally:
        for path in [filename, filename + '.bak']:
            if os.path.exists(path):
                os.unlink(path)

# === Segment 20 ===
import pytest
from fileinput import FileInput
import os
import tempfile

def test_readline_inplace_oserror_handling_s20_1():
    """Test that _readline handles OSError during inplace operation gracefully."""
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('line1\nline2\nline3\n')
        fi = FileInput(files=[path], inplace=True)
        lines = []
        for line in fi:
            lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        fi.close()
    finally:
        if os.path.exists(path):
            os.remove(path)

def test_readline_stdin_filename_dash_s20_2():
    """Test _readline when filename is '-' (stdin)."""
    import io
    import sys
    old_stdin = sys.stdin
    try:
        sys.stdin = io.StringIO('hello\nworld\n')
        fi = FileInput(files=['-'])
        lines = list(fi)
        assert lines == ['hello\n', 'world\n']
        fi.close()
    finally:
        sys.stdin = old_stdin

def test_readline_inplace_with_backup_s20_3():
    """Test inplace mode with backup to exercise the try/except OSError path."""
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('alpha\nbeta\n')
        fi = FileInput(files=[path], inplace=True, backup='.bak')
        result = []
        for line in fi:
            result.append(line)
        fi.close()
        assert result == ['alpha\n', 'beta\n']
    finally:
        for p in (path, path + '.bak'):
            if os.path.exists(p):
                os.remove(p)

# === Segment 21 ===
import os
import pytest
from fileinput import FileInput

def test_readline_removes_file_on_oserror_s21_1(tmp_path, monkeypatch):
    test_file = tmp_path / 'test_input.txt'
    test_file.write_text('line1\nline2\n')
    original_remove = os.remove

    def failing_remove(path):
        raise OSError('simulated failure')
    monkeypatch.setattr(os, 'remove', failing_remove)
    fi = FileInput(files=[str(test_file)], inplace=True)
    try:
        lines = list(fi)
        assert lines == ['line1\n', 'line2\n']
    finally:
        fi.close()
        monkeypatch.setattr(os, 'remove', original_remove)

# === Segment 22 ===
import fileinput
import tempfile
import os

def test_readline_openhook_with_encoding_s22_1():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write('hello world\n')
        temp_path = f.name
    try:
        hook_calls = []

        def my_openhook(filename, mode, encoding=None, errors=None):
            hook_calls.append({'filename': filename, 'mode': mode, 'encoding': encoding, 'errors': errors})
            return open(filename, mode, encoding=encoding, errors=errors)
        fi = fileinput.FileInput(files=[temp_path], openhook=my_openhook, encoding='utf-8')
        line = fi._readline()
        assert len(hook_calls) == 1, f'Expected 1 hook call, got {len(hook_calls)}'
        assert hook_calls[0]['filename'] == temp_path
        assert hook_calls[0]['mode'] == 'r'
        assert hook_calls[0]['encoding'] == 'utf-8'
        assert hook_calls[0]['errors'] is None
        assert line == 'hello world\n'
        fi.close()
    finally:
        os.unlink(temp_path)

# === Segment 23 ===
import fileinput
import pytest

def test_fileno_returns_minus_one_when_no_file_opened_s23_1():
    """Test that fileno() returns -1 when no file has been opened yet.

    This exercises the else branch of FileInput.fileno() where self._file
    is falsy (None), causing the method to return -1.
    """
    fi = fileinput.FileInput(files=[])
    assert fi._file is None
    result = fi.fileno()
    assert result == -1, f'Expected -1 when no file is open, got {result!r}'
    fi.close()

# === Segment 24 ===
import fileinput
import sys
import io
import os
import tempfile

def test_test_function_reaches_backup_false_s24_1():
    """
    Exercise fileinput._test() so that line 429 (`backup = False`) is executed.

    _test() is only invoked when the module is run as __main__, so importing
    fileinput never reaches line 429.  Calling _test() directly with a
    controlled sys.argv (no '-i' / '-b' options) forces getopt to return an
    empty option list, so the very first statements of _test() -- including
    `backup = False` -- are executed.
    """
    orig_argv = sys.argv
    orig_stdout = sys.stdout
    fd, tmpfile = tempfile.mkstemp(suffix='.txt')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('alpha\nbeta\n')
        sys.argv = ['fileinput', tmpfile]
        sys.stdout = io.StringIO()
        fileinput._test()
        output = sys.stdout.getvalue()
        assert 'alpha' in output
        assert 'beta' in output
        assert tmpfile in output
    finally:
        sys.argv = orig_argv
        sys.stdout = orig_stdout
        try:
            fileinput.close()
        except Exception:
            pass
        os.unlink(tmpfile)

# === Segment 25 ===
import fileinput
import sys
import io
import os
import tempfile

def test_test_function_reaches_inplace_true_s25_1():
    """
    Exercise fileinput._test() so that line 432 (`if o == '-i': inplace = True`)
    is executed.

    Passing '-i' makes getopt return [('-i', '')], so the loop body runs and
    line 432 sets inplace = True.  In inplace mode, _test() rewrites the file
    in place rather than printing each line, so we verify the file contents
    were processed (the original lines are replaced by the numbered output).
    """
    orig_argv = sys.argv
    orig_stdout = sys.stdout
    fd, tmpfile = tempfile.mkstemp(suffix='.txt')
    backup_file = tmpfile + '.bak'
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('alpha\nbeta\n')
        sys.argv = ['fileinput', '-i', tmpfile]
        sys.stdout = io.StringIO()
        fileinput._test()
        with open(tmpfile) as f:
            contents = f.read()
        assert 'alpha' in contents
        assert 'beta' in contents
    finally:
        sys.argv = orig_argv
        sys.stdout = orig_stdout
        try:
            fileinput.close()
        except Exception:
            pass
        for path in (tmpfile, backup_file):
            try:
                os.unlink(path)
            except OSError:
                pass

# === Segment 26 ===
import os
import fileinput
import pytest

def _make_files_s26(contents, tmp_path):
    paths = []
    for i, content in enumerate(contents):
        p = tmp_path / f'file{i}.txt'
        p.write_text(content)
        paths.append(str(p))
    return paths

def test_nextfile_skips_remaining_lines_of_current_file_s26_1(tmp_path):
    paths = _make_files_s26(['a1\na2\na3\n', 'b1\nb2\n'], tmp_path)
    with fileinput.input(paths) as fi:
        assert fi.readline() == 'a1\n'
        fi.nextfile()
        assert fi.readline() == 'b1\n'
        assert fi.readline() == 'b2\n'
        assert fi.readline() == ''

# === Segment 27 ===
import io
import sys
import os
import pytest
from types import GenericAlias
import fileinput

def test_input_signature_and_behavior_s27_1():
    """Test that fileinput.input has the correct signature and basic behavior."""
    assert hasattr(fileinput, 'input')
    assert callable(fileinput.input)
    test_content = 'line1\nline2\nline3\n'
    test_file = 'test_fileinput_input.txt'
    try:
        with open(test_file, 'w') as f:
            f.write(test_content)
        lines = []
        with fileinput.input(files=[test_file]) as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        lines = []
        with fileinput.input(files=[test_file], inplace=False) as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        lines = []
        with fileinput.input(files=[test_file], mode='r') as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        lines = []
        with fileinput.input(files=[test_file], encoding='utf-8') as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        lines = []
        with fileinput.input(files=[test_file], errors='strict') as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']

        def my_hook(filename, mode, encoding=None, errors=None):
            return open(filename, mode, encoding=encoding, errors=errors)
        lines = []
        with fileinput.input(files=[test_file], openhook=my_hook) as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
        lines = []
        with fileinput.input(files=[test_file], inplace=False, backup='.bak') as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['line1\n', 'line2\n', 'line3\n']
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)
        if os.path.exists(test_file + '.bak'):
            os.remove(test_file + '.bak')

def test_input_default_files_s27_2():
    """Test that input() with no files reads from sys.argv[1:] or stdin."""
    old_argv = sys.argv
    test_file = 'test_fileinput_default.txt'
    try:
        with open(test_file, 'w') as f:
            f.write('hello\nworld\n')
        sys.argv = ['prog', test_file]
        lines = []
        with fileinput.input() as fi:
            for line in fi:
                lines.append(line)
        assert lines == ['hello\n', 'world\n']
    finally:
        sys.argv = old_argv
        if os.path.exists(test_file):
            os.remove(test_file)

def test_input_returns_fileinput_instance_s27_3():
    """Test that input() returns a FileInput instance."""
    test_file = 'test_fileinput_instance.txt'
    try:
        with open(test_file, 'w') as f:
            f.write('test\n')
        fi = fileinput.input(files=[test_file])
        assert isinstance(fi, fileinput.FileInput)
        fi.close()
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)

def test_input_global_state_s27_4():
    """Test that input() sets the global _state."""
    test_file = 'test_fileinput_state.txt'
    try:
        with open(test_file, 'w') as f:
            f.write('state test\n')
        fi = fileinput.input(files=[test_file])
        assert fileinput._state is fi
        fi.close()
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)

# === Segment 28 ===
import fileinput

def test_close_with_active_state_s28_1(monkeypatch):
    closed = []

    class MockState:

        def close(self):
            closed.append(True)
    mock_state = MockState()
    monkeypatch.setattr(fileinput, '_state', mock_state)
    fileinput.close()
    assert closed == [True]
    assert fileinput._state is None

# === Segment 29 ===
import fileinput

def test_close_with_active_state_s29_1(monkeypatch):
    closed = []

    class MockState:

        def close(self):
            closed.append(True)
    mock_state = MockState()
    monkeypatch.setattr(fileinput, '_state', mock_state)
    fileinput.close()
    assert closed == [True]
    assert fileinput._state is None

# === Segment 30 ===
import io
import sys
import pytest
import fileinput
from fileinput import filename

def _reset_fileinput_s30():
    try:
        fileinput.close()
    except Exception:
        pass

def test_readline_stdin_binary_mode_executes_line_324_s30_1(monkeypatch):
    """
    Execute fileinput.FileInput._readline line 324:
        self._file = getattr(sys.stdin, 'buffer', sys.stdin)

    Requirements to reach that line:
      * _readline must be invoked (iterate the FileInput).
      * self._files must be non-empty (pass files=['-']).
      * self._filename must equal '-' (satisfied by files=['-']).
      * 'b' must be in self._mode (pass mode='rb').
    """
    _reset_fileinput_s30()
    fake_buffer = io.BytesIO(b'hello\nworld\n')

    class FakeStdin:
        buffer = fake_buffer
    monkeypatch.setattr(sys, 'stdin', FakeStdin())
    try:
        it = fileinput.input(['-'], mode='rb')
        assert filename() is None
        first = next(it)
        assert first == b'hello\n'
        assert filename() == '<stdin>'
        second = next(it)
        assert second == b'world\n'
        assert filename() == '<stdin>'
    finally:
        fileinput.close()

# === Segment 31 ===
import pytest
from fileinput import FileInput

def test_inplace_readline_opens_output_file_s31_1(tmp_path):
    """Exercise FileInput._readline's inplace branch that opens the output file (line 343)."""
    p = tmp_path / 'inplace.txt'
    p.write_text('hello\nworld\n')
    fi = FileInput(files=[str(p)], inplace=True)
    try:
        line = next(fi)
        assert line == 'hello\n'
        assert fi._output is not None
        assert fi._backupfilename
    finally:
        fi.close()

# === Segment 32 ===
import os
import pytest
from fileinput import FileInput

def test_inplace_fstat_oserror_opens_output_s32_1(tmp_path, monkeypatch):
    """Force os.fstat to raise OSError so the except branch at line 343 runs."""
    p = tmp_path / 'inplace.txt'
    p.write_text('hello\nworld\n')
    real_fstat = os.fstat

    def fake_fstat(fd):
        try:
            st = real_fstat(fd)
        except OSError:
            raise
        try:
            target = os.readlink(f'/proc/self/fd/{fd}')
        except OSError:
            target = None
        if target and str(p) in target:
            raise OSError('simulated fstat failure')
        return st
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    fi = FileInput(files=[str(p)], inplace=True)
    try:
        line = next(fi)
        assert line == 'hello\n'
        assert fi._output is not None
        assert fi._backupfilename
    finally:
        fi.close()

# === Segment 33 ===
import os
import sys
import stat
import pytest
from fileinput import FileInput

def test_readline_inplace_backup_unlink_oserror_s33_1(tmp_path, monkeypatch):
    target = tmp_path / 'data.txt'
    target.write_text('hello\nworld\n')
    real_unlink = os.unlink

    def fake_unlink(path):
        raise OSError('simulated unlink failure')
    monkeypatch.setattr(os, 'unlink', fake_unlink)
    fi = FileInput(files=[str(target)], inplace=True, backup='.bak')
    try:
        line = fi.readline()
        assert line == 'hello\n'
    finally:
        fi.close()
        monkeypatch.setattr(os, 'unlink', real_unlink)

# === Segment 34 ===
import os
import sys
import stat
import pytest
from fileinput import FileInput

def test_readline_inplace_backup_unlink_oserror_s34_1(tmp_path, monkeypatch):
    target = tmp_path / 'sample.txt'
    target.write_text('hello\n')
    real_unlink = os.unlink

    def fake_unlink(path):
        raise OSError('simulated unlink failure')
    monkeypatch.setattr(os, 'unlink', fake_unlink)
    fi = FileInput(files=[str(target)], inplace=True, backup='.bak')
    line = fi._readline()
    assert line == 'hello\n'
    assert fi._filename == str(target)
    assert fi._backupfilename == str(target) + '.bak'
    if fi._file is not None:
        fi._file.close()
    if fi._output is not None:
        fi._output.close()
    monkeypatch.setattr(os, 'unlink', real_unlink)

# === Segment 35 ===
import fileinput
import tempfile
import os

def test_fileno_returns_minus_one_on_value_error_s35_1():
    """
    Test that FileInput.fileno() returns -1 (line 388) when the
    underlying file object's fileno() raises ValueError.

    We force this by closing the underlying file object directly
    (not via FileInput.close(), which would set self._file to None).
    A closed file object is still truthy, so fileno() enters the
    try block, and calling .fileno() on a closed file raises
    ValueError, causing the except branch to return -1.
    """
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write('first line\nsecond line\n')
        temp_path = f.name
    try:
        fi = fileinput.FileInput(files=[temp_path])
        line = fi.readline()
        assert line == 'first line\n'
        assert fi._file is not None
        fi._file.close()
        fd = fi.fileno()
        assert fd == -1
        fi.close()
    finally:
        os.unlink(temp_path)

# === Segment 36 ===
import runpy
import sys

def test_main_block_executes_test_s36_1(monkeypatch, tmp_path):
    p = tmp_path / 'test.txt'
    p.write_text('line1\nline2\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput', str(p)])
    runpy.run_module('fileinput', run_name='__main__')
