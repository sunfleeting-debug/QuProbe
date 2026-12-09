# === Segment 0 ===
import io
import os
import sys
import warnings
import pytest
import fileinput
from fileinput import FileInput

def test_init_files_str_s0_1():
    fi = FileInput('somefile.txt')
    assert fi._files == ('somefile.txt',)
    assert fi._inplace is False
    assert fi._backup == ''
    assert fi._savestdout is None
    assert fi._output is None
    assert fi._filename is None
    assert fi._startlineno == 0
    assert fi._filelineno == 0
    assert fi._file is None
    assert fi._isstdin is False
    assert fi._backupfilename is None
    assert fi._encoding is None
    assert fi._errors is None
    assert fi._mode == 'r'
    assert fi._write_mode == 'w'
    assert fi._openhook is None

def test_init_files_pathlike_s0_2():
    p = os.fspath('somefile.txt')
    fi = FileInput(p)
    assert fi._files == (p,)

def test_init_files_none_uses_argv_s0_3(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'a.txt', 'b.txt'])
    fi = FileInput(None)
    assert fi._files == ('a.txt', 'b.txt')

def test_init_files_empty_uses_stdin_s0_4(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput(None)
    assert fi._files == ('-',)

def test_init_files_empty_list_uses_stdin_s0_5():
    fi = FileInput([])
    assert fi._files == ('-',)

def test_init_files_iterable_converted_to_tuple_s0_6():
    fi = FileInput(iter(['x.txt', 'y.txt']))
    assert fi._files == ('x.txt', 'y.txt')

def test_init_inplace_and_backup_s0_7():
    fi = FileInput('f.txt', inplace=True, backup='.bak')
    assert fi._inplace is True
    assert fi._backup == '.bak'

def test_init_encoding_errors_s0_8():
    fi = FileInput('f.txt', encoding='utf-8', errors='strict')
    assert fi._encoding == 'utf-8'
    assert fi._errors == 'strict'

class _FakeFlags:

    def __init__(self, warn_default_encoding):
        self.warn_default_encoding = warn_default_encoding

def test_init_warn_default_encoding_s0_9(monkeypatch):
    monkeypatch.setattr(sys, 'flags', _FakeFlags(True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput('f.txt')
    assert any((issubclass(x.category, EncodingWarning) for x in w))

def test_init_no_warn_when_encoding_given_s0_10(monkeypatch):
    monkeypatch.setattr(sys, 'flags', _FakeFlags(True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput('f.txt', encoding='utf-8')
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_init_no_warn_when_binary_mode_s0_11(monkeypatch):
    monkeypatch.setattr(sys, 'flags', _FakeFlags(True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput('f.txt', mode='rb')
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_init_no_warn_when_openhook_s0_12(monkeypatch):
    monkeypatch.setattr(sys, 'flags', _FakeFlags(True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput('f.txt', openhook=lambda *a, **k: None)
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_init_invalid_mode_s0_13():
    with pytest.raises(ValueError, match="FileInput opening mode must be 'r' or 'rb'"):
        FileInput('f.txt', mode='w')

def test_init_write_mode_rb_s0_14():
    fi = FileInput('f.txt', mode='rb')
    assert fi._mode == 'rb'
    assert fi._write_mode == 'wb'

def test_init_openhook_inplace_raises_s0_15():
    with pytest.raises(ValueError, match='FileInput cannot use an opening hook in inplace mode'):
        FileInput('f.txt', inplace=True, openhook=lambda *a, **k: None)

def test_init_openhook_not_callable_raises_s0_16():
    with pytest.raises(ValueError, match='FileInput openhook must be callable'):
        FileInput('f.txt', openhook=42)

def test_init_openhook_valid_s0_17():
    hook = lambda *a, **k: None
    fi = FileInput('f.txt', openhook=hook)
    assert fi._openhook is hook

# === Segment 1 ===
import io
import os
import sys
import tempfile
import pytest
import fileinput

def test_nextfile_restores_stdout_and_closes_output_and_file_s1_1():
    saved_stdout = sys.stdout
    fake_stdout = io.StringIO()
    output = io.StringIO()
    fi = fileinput.FileInput(files=(), inplace=False)
    fi._savestdout = fake_stdout
    fi._output = output
    fd, path = tempfile.mkstemp()
    os.close(fd)
    f = open(path, 'r')
    fi._file = f
    fi._isstdin = False
    try:
        fi.nextfile()
        assert sys.stdout is fake_stdout
        assert output.closed
        assert f.closed
        assert fi._savestdout is None
        assert fi._output is None
        assert fi._file is None
        assert fi._isstdin is False
    finally:
        sys.stdout = saved_stdout
        if not f.closed:
            f.close()
        os.unlink(path)

def test_nextfile_unlinks_backup_when_no_backup_requested_s1_2():
    fd, path = tempfile.mkstemp()
    os.close(fd)
    assert os.path.exists(path)
    fi = fileinput.FileInput(files=(), inplace=False)
    fi._backupfilename = path
    fi._backup = ''
    try:
        fi.nextfile()
        assert not os.path.exists(path)
        assert fi._backupfilename is None
    finally:
        if os.path.exists(path):
            os.unlink(path)

def test_nextfile_ignores_oserror_when_unlinking_backup_s1_3():
    tmpdir = tempfile.mkdtemp()
    fi = fileinput.FileInput(files=(), inplace=False)
    fi._backupfilename = tmpdir
    fi._backup = ''
    try:
        fi.nextfile()
        assert fi._backupfilename is None
    finally:
        os.rmdir(tmpdir)

def test_nextfile_no_savestdout_no_output_no_file_s1_4():
    fi = fileinput.FileInput(files=(), inplace=False)
    fi._savestdout = None
    fi._output = None
    fi._file = None
    fi._isstdin = True
    fi.nextfile()
    assert fi._savestdout is None
    assert fi._output is None
    assert fi._file is None
    assert fi._isstdin is False

# === Segment 2 ===
import io
import os
import sys
import gzip
import bz2
import tempfile
import pytest
import fileinput

def test_hook_compressed_plain_text_default_encoding_s2_1():
    fd, path = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write('hello plain')
        stream = fileinput.hook_compressed(path, 'r')
        try:
            assert isinstance(stream, io.TextIOWrapper)
            assert stream.read() == 'hello plain'
        finally:
            stream.close()
    finally:
        os.unlink(path)

def test_hook_compressed_plain_text_explicit_encoding_s2_2():
    fd, path = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write('explicit')
        stream = fileinput.hook_compressed(path, 'r', encoding='utf-8')
        try:
            assert stream.read() == 'explicit'
        finally:
            stream.close()
    finally:
        os.unlink(path)

def test_hook_compressed_gzip_text_mode_s2_3():
    fd, path = tempfile.mkstemp(suffix='.gz')
    os.close(fd)
    try:
        with gzip.open(path, 'wt', encoding='utf-8') as f:
            f.write('gzip text')
        stream = fileinput.hook_compressed(path, 'r')
        try:
            assert isinstance(stream, io.TextIOWrapper)
            assert stream.read() == 'gzip text'
        finally:
            stream.close()
    finally:
        os.unlink(path)

def test_hook_compressed_gzip_binary_mode_s2_4():
    fd, path = tempfile.mkstemp(suffix='.gz')
    os.close(fd)
    try:
        with gzip.open(path, 'wb') as f:
            f.write(b'gzip bytes')
        stream = fileinput.hook_compressed(path, 'rb')
        try:
            assert not isinstance(stream, io.TextIOWrapper)
            assert stream.read() == b'gzip bytes'
        finally:
            stream.close()
    finally:
        os.unlink(path)

def test_hook_compressed_bz2_text_mode_s2_5():
    fd, path = tempfile.mkstemp(suffix='.bz2')
    os.close(fd)
    try:
        with bz2.open(path, 'wt', encoding='utf-8') as f:
            f.write('bz2 text')
        stream = fileinput.hook_compressed(path, 'r')
        try:
            assert isinstance(stream, io.TextIOWrapper)
            assert stream.read() == 'bz2 text'
        finally:
            stream.close()
    finally:
        os.unlink(path)

def test_hook_compressed_bz2_binary_mode_s2_6():
    fd, path = tempfile.mkstemp(suffix='.bz2')
    os.close(fd)
    try:
        with bz2.open(path, 'wb') as f:
            f.write(b'bz2 bytes')
        stream = fileinput.hook_compressed(path, 'rb')
        try:
            assert not isinstance(stream, io.TextIOWrapper)
            assert stream.read() == b'bz2 bytes'
        finally:
            stream.close()
    finally:
        os.unlink(path)

# === Segment 3 ===
import io
import os
import sys
import pytest
from fileinput import FileInput

def test_next_returns_lines_and_increments_filelineno_s3_1(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('one\ntwo\n')
    fi = FileInput([str(p)])
    try:
        assert next(fi) == 'one\n'
        assert fi.filelineno() == 1
        assert next(fi) == 'two\n'
        assert fi.filelineno() == 2
    finally:
        fi.close()

def test_next_raises_stopiteration_when_no_files_s3_2(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO(''))
    fi = FileInput([])
    try:
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_moves_to_next_file_s3_3(tmp_path):
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    p1.write_text('a1\n')
    p2.write_text('b1\n')
    fi = FileInput([str(p1), str(p2)])
    try:
        assert next(fi) == 'a1\n'
        assert next(fi) == 'b1\n'
        assert fi.filename() == str(p2)
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

def test_next_skips_empty_file_s3_4(tmp_path):
    p1 = tmp_path / 'empty.txt'
    p2 = tmp_path / 'b.txt'
    p1.write_text('')
    p2.write_text('b1\n')
    fi = FileInput([str(p1), str(p2)])
    try:
        assert next(fi) == 'b1\n'
        assert fi.filename() == str(p2)
    finally:
        fi.close()

def test_next_stdin_s3_5(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('stdin-line\n'))
    fi = FileInput(['-'])
    try:
        assert next(fi) == 'stdin-line\n'
        assert fi.isstdin() is True
        with pytest.raises(StopIteration):
            next(fi)
    finally:
        fi.close()

# === Segment 4 ===
import io
import os
import sys
import tempfile
import pytest
from fileinput import FileInput

def test_readline_returns_lines_and_advances_filelineno_s4_1():
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
        f.write('alpha\nbeta\n')
        name = f.name
    try:
        fi = FileInput([name])
        try:
            assert fi.readline() == 'alpha\n'
            assert fi.filelineno() == 1
            assert fi.readline() == 'beta\n'
            assert fi.filelineno() == 2
            assert fi.readline() == ''
            assert fi.readline() == ''
        finally:
            fi.close()
    finally:
        os.unlink(name)

def test_readline_multiple_files_transitions_s4_2():
    with tempfile.NamedTemporaryFile('w', delete=False) as f1:
        f1.write('one\n')
        name1 = f1.name
    with tempfile.NamedTemporaryFile('w', delete=False) as f2:
        f2.write('two\n')
        name2 = f2.name
    try:
        fi = FileInput([name1, name2])
        try:
            assert fi.readline() == 'one\n'
            assert fi.filelineno() == 1
            assert fi.readline() == 'two\n'
            assert fi.filelineno() == 1
            assert fi.readline() == ''
            assert fi.readline() == ''
        finally:
            fi.close()
    finally:
        os.unlink(name1)
        os.unlink(name2)

def test_readline_empty_file_immediately_returns_empty_s4_3():
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
        name = f.name
    try:
        fi = FileInput([name])
        try:
            assert fi.readline() == ''
            assert fi.readline() == ''
        finally:
            fi.close()
    finally:
        os.unlink(name)

def test_readline_stdin_s4_4():
    old_stdin = sys.stdin
    sys.stdin = io.StringIO('stdin-line\n')
    try:
        fi = FileInput(['-'])
        try:
            assert fi.readline() == 'stdin-line\n'
            assert fi.filelineno() == 1
            assert fi.readline() == ''
            assert fi.readline() == ''
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 5 ===
import io
import sys
import os
import pytest
import fileinput

def test_input_creates_state_and_returns_it_s5_1():
    fileinput._state = None
    try:
        state = fileinput.input(files=[])
        assert state is fileinput._state
        assert isinstance(state, fileinput.FileInput)
    finally:
        fileinput._state = None

def test_input_raises_when_already_active_s5_2():
    fileinput._state = None
    try:
        state = fileinput.input(files=[])
        state._file = object()
        with pytest.raises(RuntimeError, match='input\\(\\) already active'):
            fileinput.input(files=[])
    finally:
        fileinput._state = None

def test_input_raises_when_state_has_file_s5_3():
    fileinput._state = None
    try:
        state = fileinput.FileInput(files=[])
        state._file = object()
        fileinput._state = state
        with pytest.raises(RuntimeError, match='input\\(\\) already active'):
            fileinput.input(files=[])
    finally:
        fileinput._state = None

def test_input_passes_parameters_to_fileinput_s5_4():
    fileinput._state = None
    try:
        state = fileinput.input(files=[], inplace=False, backup='.bak', mode='r', openhook=None, encoding='utf-8', errors='strict')
        assert state is fileinput._state
        assert isinstance(state, fileinput.FileInput)
    finally:
        fileinput._state = None

# === Segment 6 ===
import fileinput
import io
import sys
import os
import pytest

def test_close_with_active_state_s6_1():
    """Cover lines 95-99 when _state is not None."""
    fileinput.input(files=[])
    assert fileinput._state is not None
    state = fileinput._state
    fileinput.close()
    assert fileinput._state is None
    assert state._file is None

def test_close_when_state_is_none_s6_2():
    """Cover lines 95-98 when _state is already None (branch: if state is falsy)."""
    fileinput._state = None
    fileinput.close()
    assert fileinput._state is None

def test_close_with_real_file_s6_3(tmp_path):
    """Cover lines 95-99 with a real file to ensure state.close() works."""
    p = tmp_path / 'sample.txt'
    p.write_text('hello\nworld\n')
    fi = fileinput.input(files=[str(p)])
    assert fileinput._state is not None
    line = fi.readline()
    assert line == 'hello\n'
    fileinput.close()
    assert fileinput._state is None
    assert fi._file is None

def test_close_idempotent_s6_4():
    """Calling close twice should be safe and cover both branches."""
    fileinput.input(files=[])
    assert fileinput._state is not None
    fileinput.close()
    assert fileinput._state is None
    fileinput.close()
    assert fileinput._state is None

# === Segment 7 ===
import io
import os
import sys
import pytest
from fileinput import FileInput

def test_fileno_with_real_file_s7_1(tmp_path):
    """Cover lines 384, 385, 386: self._file truthy, fileno() succeeds."""
    p = tmp_path / 'sample.txt'
    p.write_text('hello\n')
    fi = FileInput(files=[str(p)])
    try:
        line = fi.readline()
        assert line == 'hello\n'
        assert fi._file is not None
        fd = fi.fileno()
        assert isinstance(fd, int)
        assert fd >= 0
        assert fd == fi._file.fileno()
    finally:
        fi.close()

def test_fileno_valueerror_returns_minus_one_s7_2():
    """Cover lines 384, 385, 387, 388: fileno() raises ValueError -> -1."""
    fi = FileInput(files=['-'])
    try:

        class BadFile:

            def fileno(self):
                raise ValueError('no fileno')

            def readline(self):
                return ''

            def close(self):
                pass
        fi._file = BadFile()
        assert fi.fileno() == -1
    finally:
        fi.close()

def test_fileno_no_file_returns_minus_one_s7_3():
    """Cover lines 384, 389, 390: self._file falsy -> -1."""
    fi = FileInput(files=['-'])
    try:
        fi._file = None
        assert fi.fileno() == -1
    finally:
        fi.close()

# === Segment 8 ===
import io
import sys
import os
import pytest
import fileinput

def test_nextfile_no_active_input_raises_runtime_error_s8_1():
    fileinput.close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError) as excinfo:
        fileinput.nextfile()
    assert str(excinfo.value) == 'no active input()'

def test_nextfile_with_active_input_delegates_to_state_s8_2(tmp_path):
    f1 = tmp_path / 'a.txt'
    f2 = tmp_path / 'b.txt'
    f1.write_text('line1\nline2\n')
    f2.write_text('line3\nline4\n')
    fi = fileinput.input(files=[str(f1), str(f2)])
    try:
        assert fi.readline() == 'line1\n'
        assert fileinput.filename() == str(f1)
        fileinput.nextfile()
        assert fi.readline() == 'line3\n'
        assert fileinput.filename() == str(f2)
    finally:
        fileinput.close()
        assert fileinput._state is None

# === Segment 9 ===
import fileinput
import pytest

def test_filename_raises_runtime_error_when_no_active_input_s9_1():
    fileinput.close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.filename()
    fileinput.close()

# === Segment 10 ===
import builtins
import pytest
import fileinput

def test_lineno_raises_when_no_active_input_s10_1():
    fileinput._state = None
    with pytest.raises(RuntimeError, match='no active input()'):
        fileinput.lineno()

def test_lineno_returns_cumulative_line_number_s10_2():
    import tempfile
    import os
    fd, path = tempfile.mkstemp(text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('line1\nline2\nline3\n')
        fi = fileinput.input(files=(path,))
        try:
            assert fileinput.lineno() == 0
            line = fi.readline()
            assert line == 'line1\n'
            assert fileinput.lineno() == 1
            line = fi.readline()
            assert line == 'line2\n'
            assert fileinput.lineno() == 2
            line = fi.readline()
            assert line == 'line3\n'
            assert fileinput.lineno() == 3
            assert fi.readline() == ''
            assert fileinput.lineno() == 3
        finally:
            fi.close()
    finally:
        os.unlink(path)
        fileinput._state = None

# === Segment 11 ===
import io
import os
import sys
import tempfile
import fileinput
import pytest

def _reset_fileinput_state():
    try:
        fileinput.close()
    except Exception:
        pass
    fileinput._state = None

def test_filelineno_raises_when_no_active_input_s11_1():
    _reset_fileinput_state()
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.filelineno()
    _reset_fileinput_state()

def test_filelineno_returns_current_file_line_number_s11_2():
    _reset_fileinput_state()
    fd, path = tempfile.mkstemp(text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('alpha\nbeta\ngamma\n')
        fi = fileinput.FileInput([path])
        try:
            assert fi.filelineno() == 0
            assert fi.readline() == 'alpha\n'
            assert fi.filelineno() == 1
            assert fi.readline() == 'beta\n'
            assert fi.filelineno() == 2
            assert fi.readline() == 'gamma\n'
            assert fi.filelineno() == 3
            assert fi.readline() == ''
            assert fi.filelineno() == 3
        finally:
            fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        _reset_fileinput_state()

def test_filelineno_module_level_with_active_input_s11_3():
    _reset_fileinput_state()
    fd, path = tempfile.mkstemp(text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('one\ntwo\n')
        old_stdin = sys.stdin
        try:
            sys.stdin = io.StringIO('')
            fileinput.input([path])
            assert fileinput.filelineno() == 0
            assert fileinput._state.readline() == 'one\n'
            assert fileinput.filelineno() == 1
            assert fileinput._state.readline() == 'two\n'
            assert fileinput.filelineno() == 2
        finally:
            fileinput.close()
            sys.stdin = old_stdin
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        _reset_fileinput_state()

# === Segment 12 ===
import fileinput
import pytest

def test_fileno_no_active_input_raises_runtime_error_s12_1():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.fileno()

def test_fileno_returns_current_file_descriptor_s12_2(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('hello\n')
    try:
        with fileinput.input(files=[str(p)]) as fi:
            line = fi.readline()
            assert line == 'hello\n'
            fd = fileinput.fileno()
            assert isinstance(fd, int)
            assert fd >= 0
            assert fd == fi._file.fileno()
    finally:
        fileinput.close()

# === Segment 13 ===
import builtins
import io
import os
import sys
import tempfile
import fileinput
import pytest

def _reset_fileinput_state_s13():
    try:
        fileinput.close()
    except Exception:
        pass
    fileinput._state = None

def test_isfirstline_raises_when_no_active_input_s13_1():
    _reset_fileinput_state_s13()
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.isfirstline()
    _reset_fileinput_state_s13()

def test_isfirstline_returns_true_for_first_line_and_false_after_s13_2():
    _reset_fileinput_state_s13()
    fd, path = tempfile.mkstemp(text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('first\nsecond\n')
        fi = fileinput.input(files=[path])
        assert fi.readline() == 'first\n'
        assert fileinput.isfirstline() is True
        assert fi.readline() == 'second\n'
        assert fileinput.isfirstline() is False
    finally:
        _reset_fileinput_state_s13()
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 14 ===
import builtins
import io
import sys
import pytest
import fileinput

def test_isstdin_no_active_input_raises_runtime_error_s14_1():
    fileinput.close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError) as excinfo:
        fileinput.isstdin()
    assert str(excinfo.value) == 'no active input()'

def test_isstdin_returns_true_for_stdin_s14_2(monkeypatch):
    fake_stdin = io.StringIO('hello\nworld\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fileinput.close()
    try:
        it = fileinput.input(files=('-',))
        assert fileinput._state is not None
        line = next(it)
        assert line == 'hello\n'
        assert fileinput.isstdin() is True
    finally:
        fileinput.close()
    assert fileinput._state is None

def test_isstdin_returns_false_for_regular_file_s14_3(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('alpha\nbeta\n', encoding='utf-8')
    fileinput.close()
    try:
        it = fileinput.input(files=(str(p),))
        assert fileinput._state is not None
        line = next(it)
        assert line == 'alpha\n'
        assert fileinput.isstdin() is False
    finally:
        fileinput.close()
    assert fileinput._state is None

# === Segment 15 ===
import builtins
import io
import os
import tempfile
import fileinput

def test_hook_encoded_returns_callable_and_opens_with_encoding_and_errors_s15_1():
    openhook = fileinput.hook_encoded('utf-8', 'strict')
    assert callable(openhook)
    fd, path = tempfile.mkstemp()
    try:
        os.close(fd)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('héllo\n')
        fh = openhook(path, 'r')
        try:
            assert isinstance(fh, io.TextIOWrapper)
            assert fh.encoding.lower().replace('-', '') == 'utf8'
            assert fh.errors == 'strict'
            assert fh.read() == 'héllo\n'
        finally:
            fh.close()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

def test_hook_encoded_default_errors_is_none_s15_2():
    openhook = fileinput.hook_encoded('utf-8')
    assert callable(openhook)
    fd, path = tempfile.mkstemp()
    try:
        os.close(fd)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('data\n')
        fh = openhook(path, 'r')
        try:
            assert fh.encoding.lower().replace('-', '') == 'utf8'
            assert fh.errors in (None, 'strict')
            assert fh.read() == 'data\n'
        finally:
            fh.close()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

def test_hook_encoded_openhook_passes_arguments_to_open_s15_3(monkeypatch):
    calls = []
    real_open = builtins.open

    def fake_open(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return real_open(filename, mode, encoding=encoding, errors=errors)
    monkeypatch.setattr(builtins, 'open', fake_open)
    openhook = fileinput.hook_encoded('latin-1', 'replace')
    fd, path = tempfile.mkstemp()
    try:
        os.close(fd)
        with real_open(path, 'w', encoding='latin-1') as f:
            f.write('abc\n')
        fh = openhook(path, 'r')
        try:
            assert calls == [(path, 'r', 'latin-1', 'replace')]
            assert fh.read() == 'abc\n'
        finally:
            fh.close()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# === Segment 16 ===
import fileinput

def test_fileinput_iter_returns_self_s16_1():
    fi = fileinput.FileInput(files=())
    try:
        result = iter(fi)
        assert result is fi
    finally:
        fi.close()

def test_fileinput_iter_returns_self_with_files_s16_2():
    fi = fileinput.FileInput(files=('nonexistent_file_for_iter_test.txt',))
    try:
        result = iter(fi)
        assert result is fi
    finally:
        fi.close()

# === Segment 17 ===
import io
import sys
import os
import pytest
import fileinput

def test__test_full_coverage_s17_1(monkeypatch, tmp_path, capsys):
    f1 = tmp_path / 'a.txt'
    f1.write_bytes(b'line1\nline2\r\nline3\r')
    f2 = tmp_path / 'b.txt'
    f2.write_bytes(b'last\n')
    argv = ['-b', '.bak', str(f1), str(f2)]
    monkeypatch.setattr(sys, 'argv', ['prog'] + argv)
    calls = []
    lines = ['line1\n', 'line2\r\n', 'line3\r', 'last\n']

    def fake_input(files=None, inplace=False, backup='', **kwargs):
        calls.append((files, inplace, backup))
        return iter(lines)
    monkeypatch.setattr(fileinput, 'input', fake_input)
    counter = {'n': 0}

    def lineno():
        counter['n'] += 1
        return counter['n']

    def filelineno():
        return counter['n']

    def filename():
        return str(f1)

    def isfirstline():
        return counter['n'] == 1
    monkeypatch.setattr(fileinput, 'lineno', lineno)
    monkeypatch.setattr(fileinput, 'filelineno', filelineno)
    monkeypatch.setattr(fileinput, 'filename', filename)
    monkeypatch.setattr(fileinput, 'isfirstline', isfirstline)
    fileinput._test()
    assert calls == [([str(f1), str(f2)], False, '.bak')]
    out = capsys.readouterr().out
    lines_out = out.splitlines()
    assert len(lines_out) == 5
    assert lines_out[0].endswith('line1')
    assert lines_out[1].endswith('line2')
    assert lines_out[2].endswith('line3')
    assert lines_out[3].endswith('last')
    assert lines_out[4].endswith(']')

def test__test_inplace_option_s17_2(monkeypatch, tmp_path, capsys):
    f = tmp_path / 'd.txt'
    f.write_bytes(b'hello\n')
    monkeypatch.setattr(sys, 'argv', ['prog', '-i', str(f)])
    calls = []

    def fake_input(files=None, inplace=False, backup='', **kwargs):
        calls.append((files, inplace, backup))
        return iter(['hello\n'])
    monkeypatch.setattr(fileinput, 'input', fake_input)
    monkeypatch.setattr(fileinput, 'lineno', lambda: 1)
    monkeypatch.setattr(fileinput, 'filename', lambda: str(f))
    monkeypatch.setattr(fileinput, 'filelineno', lambda: 1)
    monkeypatch.setattr(fileinput, 'isfirstline', lambda: True)
    fileinput._test()
    assert calls == [([str(f)], True, False)]
    out = capsys.readouterr().out
    assert 'hello' in out
    assert out.rstrip().endswith(']')

def test__test_no_options_s17_3(monkeypatch, tmp_path, capsys):
    f = tmp_path / 'c.txt'
    f.write_bytes(b'only\n')
    monkeypatch.setattr(sys, 'argv', ['prog', str(f)])
    calls = []

    def fake_input(files=None, inplace=False, backup='', **kwargs):
        calls.append((files, inplace, backup))
        return iter(['only\n'])
    monkeypatch.setattr(fileinput, 'input', fake_input)
    monkeypatch.setattr(fileinput, 'lineno', lambda: 1)
    monkeypatch.setattr(fileinput, 'filename', lambda: str(f))
    monkeypatch.setattr(fileinput, 'filelineno', lambda: 1)
    monkeypatch.setattr(fileinput, 'isfirstline', lambda: True)
    fileinput._test()
    assert calls == [([str(f)], False, False)]
    out = capsys.readouterr().out
    assert 'only' in out
    assert out.rstrip().endswith(']')

# === Segment 18 ===
import os
import sys
import pytest
import fileinput

def test_fileinput_init_pathlike_s18_1():
    p = os.fspath('somefile.txt')
    fi = fileinput.FileInput(p)
    try:
        assert fi._files == (p,)
    finally:
        fi.close()

def test_fileinput_init_pathlike_object_s18_2():

    class MyPath:

        def __fspath__(self):
            return 'mypath.txt'
    fi = fileinput.FileInput(MyPath())
    try:
        assert fi._files == ('mypath.txt',)
    finally:
        fi.close()

def test_fileinput_init_str_s18_3():
    fi = fileinput.FileInput('strfile.txt')
    try:
        assert fi._files == ('strfile.txt',)
    finally:
        fi.close()

def test_fileinput_init_none_uses_argv_s18_4(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'a.txt', 'b.txt'])
    fi = fileinput.FileInput(None)
    try:
        assert fi._files == ('a.txt', 'b.txt')
    finally:
        fi.close()

def test_fileinput_init_empty_uses_stdin_s18_5(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = fileinput.FileInput(None)
    try:
        assert fi._files == ('-',)
    finally:
        fi.close()

def test_fileinput_init_iterable_s18_6():
    fi = fileinput.FileInput(['x.txt', 'y.txt'])
    try:
        assert fi._files == ('x.txt', 'y.txt')
    finally:
        fi.close()

def test_fileinput_init_invalid_mode_s18_7():
    with pytest.raises(ValueError):
        fileinput.FileInput('f.txt', mode='w')

def test_fileinput_init_openhook_inplace_s18_8():
    with pytest.raises(ValueError):
        fileinput.FileInput('f.txt', inplace=True, openhook=lambda *a, **k: None)

def test_fileinput_init_openhook_not_callable_s18_9():
    with pytest.raises(ValueError):
        fileinput.FileInput('f.txt', openhook=42)

def test_fileinput_init_attributes_s18_10():
    fi = fileinput.FileInput('f.txt', mode='rb', encoding='utf-8', errors='strict')
    try:
        assert fi._files == ('f.txt',)
        assert fi._inplace is False
        assert fi._backup == ''
        assert fi._savestdout is None
        assert fi._output is None
        assert fi._filename is None
        assert fi._startlineno == 0
        assert fi._filelineno == 0
        assert fi._file is None
        assert fi._isstdin is False
        assert fi._backupfilename is None
        assert fi._encoding == 'utf-8'
        assert fi._errors == 'strict'
        assert fi._mode == 'rb'
        assert fi._write_mode == 'wb'
        assert fi._openhook is None
    finally:
        fi.close()

# === Segment 19 ===
import io
import os
import sys
import pytest
from fileinput import FileInput

def test_readline_empty_files_binary_s19_1():
    fi = FileInput([], mode='rb')
    fi._files = ()
    assert fi._readline() == b''

def test_readline_empty_files_text_s19_2():
    fi = FileInput([], mode='r')
    fi._files = ()
    assert fi._readline() == ''

def test_readline_stdin_binary_s19_3(monkeypatch):

    class FakeStdin:
        buffer = io.BytesIO(b'hello\n')
    monkeypatch.setattr(sys, 'stdin', FakeStdin())
    fi = FileInput(['-'], mode='rb')
    assert fi._readline() == b'hello\n'
    assert fi.isstdin() is True

def test_readline_stdin_text_s19_4(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('hello\n'))
    fi = FileInput(['-'], mode='r')
    assert fi._readline() == 'hello\n'
    assert fi.isstdin() is True

def test_readline_inplace_with_existing_backup_s19_5(tmp_path):
    p = tmp_path / 'f.txt'
    p.write_text('line1\nline2\n')
    backup = tmp_path / 'f.txt.bak'
    backup.write_text('old backup')
    fi = FileInput([str(p)], inplace=True, backup='.bak')
    try:
        assert fi._readline() == 'line1\n'
        assert os.path.exists(str(backup))
        assert backup.read_text() == 'line1\nline2\n'
    finally:
        fi.close()

def test_readline_inplace_fstat_oserror_s19_6(tmp_path, monkeypatch):
    p = tmp_path / 'f.txt'
    p.write_text('data\n')
    real_fstat = os.fstat

    def fake_fstat(fd):
        raise OSError('no fstat')
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    fi = FileInput([str(p)], inplace=True)
    try:
        assert fi._readline() == 'data\n'
    finally:
        fi.close()
        monkeypatch.setattr(os, 'fstat', real_fstat)

def test_readline_inplace_chmod_oserror_s19_7(tmp_path, monkeypatch):
    p = tmp_path / 'f.txt'
    p.write_text('data\n')
    real_chmod = os.chmod

    def fake_chmod(path, mode):
        raise OSError('no chmod')
    monkeypatch.setattr(os, 'chmod', fake_chmod)
    fi = FileInput([str(p)], inplace=True)
    try:
        assert fi._readline() == 'data\n'
    finally:
        fi.close()
        monkeypatch.setattr(os, 'chmod', real_chmod)

def test_readline_openhook_no_encoding_s19_8(tmp_path):
    p = tmp_path / 'f.txt'
    p.write_text('hooked\n')
    calls = []

    def hook(filename, mode):
        calls.append((filename, mode))
        return open(filename, mode)
    fi = FileInput([str(p)], openhook=hook)
    assert fi._readline() == 'hooked\n'
    assert calls == [(str(p), 'r')]

def test_readline_openhook_with_encoding_s19_9(tmp_path):
    p = tmp_path / 'f.txt'
    p.write_text('hooked\n')
    calls = []

    def hook(filename, mode, *, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return open(filename, mode, encoding=encoding, errors=errors)
    fi = FileInput([str(p)], openhook=hook, encoding='utf-8')
    assert fi._readline() == 'hooked\n'
    assert calls == [(str(p), 'r', 'utf-8', None)]
