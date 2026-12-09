# === Segment 0 ===
import os
import sys
import warnings
import pytest
import fileinput

def test_init_str_files_s0_1():
    fi = fileinput.FileInput('somefile.txt')
    assert fi._files == ('somefile.txt',)

def test_init_pathlike_files_s0_2():
    fi = fileinput.FileInput(os.fspath('somefile.txt'))
    assert fi._files == ('somefile.txt',)

def test_init_none_uses_argv_s0_3(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'a.txt', 'b.txt'])
    fi = fileinput.FileInput(None)
    assert fi._files == ('a.txt', 'b.txt')

def test_init_empty_uses_stdin_s0_4(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = fileinput.FileInput(None)
    assert fi._files == ('-',)

def test_init_iterable_files_s0_5():
    fi = fileinput.FileInput(['a.txt', 'b.txt'])
    assert fi._files == ('a.txt', 'b.txt')

def test_init_encoding_warning_s0_6(monkeypatch):

    class FakeFlags:
        warn_default_encoding = True
    monkeypatch.setattr(sys, 'flags', FakeFlags())
    with pytest.warns(EncodingWarning):
        fi = fileinput.FileInput('somefile.txt')
    assert fi._encoding is None

def test_init_invalid_mode_s0_7():
    with pytest.raises(ValueError):
        fileinput.FileInput('somefile.txt', mode='w')

def test_init_openhook_inplace_s0_8():

    def hook(filename, mode):
        return open(filename, mode)
    with pytest.raises(ValueError):
        fileinput.FileInput('somefile.txt', inplace=True, openhook=hook)

def test_init_openhook_not_callable_s0_9():
    with pytest.raises(ValueError):
        fileinput.FileInput('somefile.txt', openhook='notcallable')

def test_init_openhook_valid_s0_10():

    def hook(filename, mode):
        return open(filename, mode)
    fi = fileinput.FileInput('somefile.txt', openhook=hook)
    assert fi._openhook is hook
    assert fi._write_mode == 'w'

# === Segment 1 ===
import sys
import os
import pytest
import fileinput

def test_nextfile_restores_stdout_and_closes_output_s1_1(monkeypatch):
    fi = fileinput.FileInput([])
    saved = sys.stdout
    fi._savestdout = saved
    fi._output = None
    fi._file = None
    fi._isstdin = False
    fi._backupfilename = None
    fi._backup = ''
    if '_readline' in fi.__dict__:
        del fi.__dict__['_readline']
    fi.nextfile()
    assert sys.stdout is saved
    assert fi._savestdout is None
    assert fi._output is None
    assert fi._file is None
    assert fi._backupfilename is None
    assert fi._isstdin is False

def test_nextfile_closes_output_s1_2(monkeypatch):
    fi = fileinput.FileInput([])

    class FakeOutput:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
    out = FakeOutput()
    fi._output = out
    fi._savestdout = None
    fi._file = None
    fi._isstdin = False
    fi._backupfilename = None
    fi._backup = ''
    if '_readline' in fi.__dict__:
        del fi.__dict__['_readline']
    fi.nextfile()
    assert out.closed is True
    assert fi._output is None

def test_nextfile_closes_file_s1_3(monkeypatch):
    fi = fileinput.FileInput([])

    class FakeFile:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
    f = FakeFile()
    fi._file = f
    fi._isstdin = False
    fi._savestdout = None
    fi._output = None
    fi._backupfilename = None
    fi._backup = ''
    if '_readline' in fi.__dict__:
        del fi.__dict__['_readline']
    fi.nextfile()
    assert f.closed is True
    assert fi._file is None

def test_nextfile_unlinks_backup_s1_4(monkeypatch):
    fi = fileinput.FileInput([])
    unlinked = []
    monkeypatch.setattr(os, 'unlink', lambda p: unlinked.append(p))
    fi._backupfilename = '/tmp/some_backup_file'
    fi._backup = ''
    fi._file = None
    fi._isstdin = False
    fi._savestdout = None
    fi._output = None
    if '_readline' in fi.__dict__:
        del fi.__dict__['_readline']
    fi.nextfile()
    assert unlinked == ['/tmp/some_backup_file']
    assert fi._backupfilename is None

def test_nextfile_unlink_oserror_ignored_s1_5(monkeypatch):
    fi = fileinput.FileInput([])

    def raise_oserror(p):
        raise OSError('boom')
    monkeypatch.setattr(os, 'unlink', raise_oserror)
    fi._backupfilename = '/tmp/some_backup_file'
    fi._backup = ''
    fi._file = None
    fi._isstdin = False
    fi._savestdout = None
    fi._output = None
    if '_readline' in fi.__dict__:
        del fi.__dict__['_readline']
    fi.nextfile()
    assert fi._backupfilename is None
    assert fi._isstdin is False

def test_nextfile_del_readline_attributeerror_branch_s1_6(monkeypatch):
    fi = fileinput.FileInput([])
    assert '_readline' not in fi.__dict__
    fi._savestdout = None
    fi._output = None
    fi._file = None
    fi._isstdin = False
    fi._backupfilename = None
    fi._backup = ''
    fi.nextfile()
    assert fi._file is None
    assert fi._isstdin is False

# === Segment 2 ===
import io
import os
import gzip
import bz2
import pytest
import fileinput

def test_hook_compressed_plain_text_s2_1(tmp_path, monkeypatch):
    monkeypatch.setattr(fileinput, '_state', fileinput._state)
    p = tmp_path / 'plain.txt'
    p.write_text('hello\n')
    stream = fileinput.hook_compressed(str(p), 'r')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'hello\n'
    finally:
        stream.close()

def test_hook_compressed_plain_binary_s2_2(tmp_path):
    p = tmp_path / 'plain.bin'
    p.write_bytes(b'hello\n')
    stream = fileinput.hook_compressed(str(p), 'rb')
    try:
        assert not isinstance(stream, io.TextIOWrapper)
        assert stream.read() == b'hello\n'
    finally:
        stream.close()

def test_hook_compressed_gz_text_s2_3(tmp_path):
    p = tmp_path / 'data.gz'
    with gzip.open(str(p), 'wb') as f:
        f.write(b'gzipped\n')
    stream = fileinput.hook_compressed(str(p), 'r')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'gzipped\n'
    finally:
        stream.close()

def test_hook_compressed_gz_binary_s2_4(tmp_path):
    p = tmp_path / 'data.gz'
    with gzip.open(str(p), 'wb') as f:
        f.write(b'gzipped\n')
    stream = fileinput.hook_compressed(str(p), 'rb')
    try:
        assert not isinstance(stream, io.TextIOWrapper)
        assert stream.read() == b'gzipped\n'
    finally:
        stream.close()

def test_hook_compressed_bz2_text_s2_5(tmp_path):
    p = tmp_path / 'data.bz2'
    with bz2.open(str(p), 'wb') as f:
        f.write(b'bzipped\n')
    stream = fileinput.hook_compressed(str(p), 'r')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'bzipped\n'
    finally:
        stream.close()

def test_hook_compressed_bz2_binary_s2_6(tmp_path):
    p = tmp_path / 'data.bz2'
    with bz2.open(str(p), 'wb') as f:
        f.write(b'bzipped\n')
    stream = fileinput.hook_compressed(str(p), 'rb')
    try:
        assert not isinstance(stream, io.TextIOWrapper)
        assert stream.read() == b'bzipped\n'
    finally:
        stream.close()

def test_hook_compressed_explicit_encoding_s2_7(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('hello\n', encoding='utf-8')
    stream = fileinput.hook_compressed(str(p), 'r', encoding='utf-8', errors='strict')
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.read() == 'hello\n'
    finally:
        stream.close()

# === Segment 3 ===
import fileinput
import pytest

def test_next_returns_line_and_increments_filelineno_s3_1(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    monkeypatch.setattr(fi, '_readline', lambda: 'hello\n')
    fi._filelineno = 0
    fi._file = object()
    result = next(fi)
    assert result == 'hello\n'
    assert fi._filelineno == 1

def test_next_raises_stopiteration_when_no_file_s3_2(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    monkeypatch.setattr(fi, '_readline', lambda: '')
    fi._file = None
    with pytest.raises(StopIteration):
        next(fi)

def test_next_calls_nextfile_when_file_exhausted_s3_3(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    calls = []

    def fake_readline():
        return ''

    def fake_nextfile():
        calls.append(True)
        fi._file = None
    monkeypatch.setattr(fi, '_readline', fake_readline)
    monkeypatch.setattr(fi, 'nextfile', fake_nextfile)
    fi._file = object()
    with pytest.raises(StopIteration):
        next(fi)
    assert calls == [True]

# === Segment 4 ===
import fileinput
import io
import pytest

def test_readline_returns_line_and_increments_filelineno_s4_1(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    monkeypatch.setattr(fi, '_readline', lambda: 'hello\n')
    monkeypatch.setattr(fi, '_file', object())
    fi._filelineno = 0
    line = fi.readline()
    assert line == 'hello\n'
    assert fi._filelineno == 1

def test_readline_advances_to_next_file_when_exhausted_s4_2(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    calls = {'n': 0}

    def fake_readline():
        calls['n'] += 1
        if calls['n'] == 1:
            return ''
        return 'second\n'
    monkeypatch.setattr(fi, '_readline', fake_readline)
    monkeypatch.setattr(fi, '_file', object())
    nextfile_calls = []
    monkeypatch.setattr(fi, 'nextfile', lambda: nextfile_calls.append(True))
    fi._filelineno = 0
    line = fi.readline()
    assert line == 'second\n'
    assert fi._filelineno == 1
    assert nextfile_calls == [True]

def test_readline_returns_empty_when_no_file_s4_3(monkeypatch):
    fi = fileinput.FileInput(files=('dummy',))
    monkeypatch.setattr(fi, '_readline', lambda: '')
    monkeypatch.setattr(fi, '_file', None)
    fi._filelineno = 0
    line = fi.readline()
    assert line == ''
    assert fi._filelineno == 0

# === Segment 5 ===
import fileinput
import pytest

def test_fileno_with_file_s5_1(monkeypatch):
    fi = fileinput.FileInput(files=[])
    fake_file = type('FakeFile', (), {'fileno': lambda self: 42})()
    fi._file = fake_file
    try:
        assert fi.fileno() == 42
    finally:
        fi._file = None
        fi.close()

def test_fileno_with_file_raising_valueerror_s5_2(monkeypatch):
    fi = fileinput.FileInput(files=[])

    def raise_valueerror(self):
        raise ValueError('no fileno')
    fake_file = type('FakeFile', (), {'fileno': raise_valueerror})()
    fi._file = fake_file
    try:
        assert fi.fileno() == -1
    finally:
        fi._file = None
        fi.close()

def test_fileno_without_file_s5_3(monkeypatch):
    fi = fileinput.FileInput(files=[])
    fi._file = None
    try:
        assert fi.fileno() == -1
    finally:
        fi.close()

# === Segment 6 ===
import fileinput
import pytest

def test_input_raises_when_already_active_s6_1(monkeypatch, tmp_path):
    f = tmp_path / 'data.txt'
    f.write_text('hello\n')
    monkeypatch.setattr(fileinput, '_state', None)
    state = fileinput.input(files=str(f))
    try:
        assert state is fileinput._state
        state._file = object()
        with pytest.raises(RuntimeError, match='input\\(\\) already active'):
            fileinput.input(files=str(f))
    finally:
        state._file = None
        state.close()
        monkeypatch.setattr(fileinput, '_state', None)

def test_input_returns_state_and_sets_global_s6_2(monkeypatch, tmp_path):
    f = tmp_path / 'data.txt'
    f.write_text('line1\nline2\n')
    monkeypatch.setattr(fileinput, '_state', None)
    state = fileinput.input(files=str(f))
    try:
        assert state is fileinput._state
        assert isinstance(state, fileinput.FileInput)
        assert list(state) == ['line1\n', 'line2\n']
    finally:
        state.close()
        monkeypatch.setattr(fileinput, '_state', None)

# === Segment 7 ===
import fileinput
import pytest

def test_close_with_active_state_s7_1(monkeypatch, tmp_path):
    """Execute lines 95-99 with a truthy state (branch taken)."""
    f = tmp_path / 'sample.txt'
    f.write_text('hello\nworld\n')
    monkeypatch.setattr(fileinput, '_state', None)
    fi = fileinput.input(files=(str(f),))
    assert fileinput._state is fi
    fileinput.close()
    assert fileinput._state is None
    assert fi._files == ()

def test_close_with_no_active_state_s7_2(monkeypatch):
    """Execute lines 95-99 with a falsy state (branch not taken)."""
    monkeypatch.setattr(fileinput, '_state', None)
    fileinput.close()
    assert fileinput._state is None

def test_close_after_input_consumed_s7_3(monkeypatch, tmp_path):
    """Ensure close() works and cleans up after iterating input."""
    f = tmp_path / 'sample2.txt'
    f.write_text('a\nb\nc\n')
    monkeypatch.setattr(fileinput, '_state', None)
    fi = fileinput.input(files=(str(f),))
    lines = list(fi)
    assert lines == ['a\n', 'b\n', 'c\n']
    fileinput.close()
    assert fileinput._state is None
    assert fi._files == ()

# === Segment 8 ===
import fileinput
import pytest

def test_nextfile_raises_when_no_active_input_s8_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.nextfile()

def test_nextfile_delegates_to_state_s8_2(monkeypatch):
    calls = []

    class FakeState:

        def nextfile(self):
            calls.append(True)
            return 'sentinel'
    fake = FakeState()
    monkeypatch.setattr(fileinput, '_state', fake)
    result = fileinput.nextfile()
    assert result == 'sentinel'
    assert calls == [True]

# === Segment 9 ===
import fileinput
import pytest

def test_filename_no_active_input_s9_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.filename()

def test_filename_with_active_input_s9_2(monkeypatch):

    class FakeState:

        def filename(self):
            return 'fake.txt'
    monkeypatch.setattr(fileinput, '_state', FakeState())
    assert fileinput.filename() == 'fake.txt'

# === Segment 10 ===
import fileinput
import pytest

def test_lineno_no_active_input_s10_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.lineno()

def test_lineno_with_active_input_s10_2(monkeypatch):

    class FakeState:

        def lineno(self):
            return 42
    monkeypatch.setattr(fileinput, '_state', FakeState())
    assert fileinput.lineno() == 42

# === Segment 11 ===
import fileinput
import pytest

def test_filelineno_no_active_input_s11_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input()'):
        fileinput.filelineno()

def test_filelineno_with_active_input_s11_2(tmp_path, monkeypatch):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\nline3\n')
    monkeypatch.setattr(fileinput, '_state', None)
    try:
        with fileinput.input(files=[str(p)]) as f:
            assert fileinput.filelineno() == 0
            f.readline()
            assert fileinput.filelineno() == 1
            f.readline()
            assert fileinput.filelineno() == 2
    finally:
        monkeypatch.setattr(fileinput, '_state', None)

# === Segment 12 ===
import fileinput
import pytest

def test_fileno_raises_when_no_active_input_s12_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.fileno()
    assert fileinput._state is None

def test_fileno_returns_state_fileno_s12_2(monkeypatch):

    class FakeState:

        def fileno(self):
            return 42
    fake = FakeState()
    monkeypatch.setattr(fileinput, '_state', fake)
    assert fileinput.fileno() == 42
    assert fileinput._state is fake

# === Segment 13 ===
import fileinput
import pytest

def test_isfirstline_no_active_input_s13_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.isfirstline()
    assert fileinput._state is None

def test_isfirstline_with_active_input_s13_2(monkeypatch):

    class FakeState:

        def __init__(self):
            self.called = False

        def isfirstline(self):
            self.called = True
            return True
    fake = FakeState()
    monkeypatch.setattr(fileinput, '_state', fake)
    result = fileinput.isfirstline()
    assert result is True
    assert fake.called is True

# === Segment 14 ===
import sys
import pytest
import fileinput

def test_isstdin_no_active_input_s14_1(monkeypatch):
    monkeypatch.setattr(fileinput, '_state', None)
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.isstdin()

def test_isstdin_with_active_input_s14_2(monkeypatch):

    class FakeState:

        def isstdin(self):
            return True
    monkeypatch.setattr(fileinput, '_state', FakeState())
    assert fileinput.isstdin() is True

# === Segment 15 ===
import builtins
import fileinput

def test_hook_encoded_returns_callable_and_opens_with_encoding_s15_1(monkeypatch, tmp_path):
    calls = []
    real_open = builtins.open

    def fake_open(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return real_open(filename, mode, encoding=encoding, errors=errors)
    monkeypatch.setattr(builtins, 'open', fake_open)
    openhook = fileinput.hook_encoded('utf-8', errors='replace')
    assert callable(openhook)
    target = tmp_path / 'sample.txt'
    target.write_text('hello', encoding='utf-8')
    f = openhook(str(target), 'r')
    try:
        assert f.read() == 'hello'
    finally:
        f.close()
    assert calls == [(str(target), 'r', 'utf-8', 'replace')]

def test_hook_encoded_default_errors_is_none_s15_2(monkeypatch, tmp_path):
    calls = []
    real_open = builtins.open

    def fake_open(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return real_open(filename, mode, encoding=encoding, errors=errors)
    monkeypatch.setattr(builtins, 'open', fake_open)
    openhook = fileinput.hook_encoded('latin-1')
    target = tmp_path / 'sample2.txt'
    target.write_text('abc', encoding='latin-1')
    f = openhook(str(target), 'r')
    try:
        assert f.read() == 'abc'
    finally:
        f.close()
    assert calls == [(str(target), 'r', 'latin-1', None)]

# === Segment 16 ===
import fileinput
import pytest

def test_filename_returns_initial_none_s16_1():
    fi = fileinput.FileInput(files=())
    try:
        assert fi.filename() is None
    finally:
        fi.close()

def test_filename_returns_current_filename_s16_2(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('hello\nworld\n')
    fi = fileinput.FileInput(files=(str(p),))
    try:
        assert fi.filename() is None
        line = fi.readline()
        assert line == 'hello\n'
        assert fi.filename() == str(p)
    finally:
        fi.close()

def test_filename_after_nextfile_s16_3(tmp_path):
    p1 = tmp_path / 'a.txt'
    p1.write_text('a\n')
    p2 = tmp_path / 'b.txt'
    p2.write_text('b\n')
    fi = fileinput.FileInput(files=(str(p1), str(p2)))
    try:
        assert fi.readline() == 'a\n'
        assert fi.filename() == str(p1)
        fi.nextfile()
        assert fi.readline() == 'b\n'
        assert fi.filename() == str(p2)
    finally:
        fi.close()

# === Segment 17 ===
import fileinput
import pytest

def test_isfirstline_true_s17_1(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\n')
    fi = fileinput.FileInput(files=(str(p),))
    try:
        line = fi.readline()
        assert line == 'line1\n'
        assert fi.isfirstline() is True
    finally:
        fi.close()

def test_isfirstline_false_s17_2(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\n')
    fi = fileinput.FileInput(files=(str(p),))
    try:
        fi.readline()
        fi.readline()
        assert fi.isfirstline() is False
    finally:
        fi.close()

def test_isfirstline_initial_state_s17_3(tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\n')
    fi = fileinput.FileInput(files=(str(p),))
    try:
        assert fi.isfirstline() is False
    finally:
        fi.close()

# === Segment 18 ===
import fileinput
import io
import pytest

def test_isstdin_returns_false_by_default_s18_1():
    fi = fileinput.FileInput(files=())
    try:
        assert fi.isstdin() is False
    finally:
        fi.close()

def test_isstdin_returns_true_when_reading_stdin_s18_2(monkeypatch):
    monkeypatch.setattr('sys.stdin', io.StringIO('hello\nworld\n'))
    fi = fileinput.FileInput(files=('-',))
    try:
        next(fi)
        assert fi.isstdin() is True
    finally:
        fi.close()

def test_isstdin_after_nextfile_switches_to_stdin_s18_3(monkeypatch, tmp_path):
    p = tmp_path / 'sample.txt'
    p.write_text('line1\nline2\n')
    monkeypatch.setattr('sys.stdin', io.StringIO('stdin line\n'))
    fi = fileinput.FileInput(files=(str(p), '-'))
    try:
        next(fi)
        assert fi.isstdin() is False
        fi.nextfile()
        next(fi)
        assert fi.isstdin() is True
    finally:
        fi.close()

# === Segment 19 ===
import os
import sys
import pytest
import fileinput

def test_readline_binary_empty_files_s19_1(monkeypatch):
    fi = fileinput.FileInput([])
    fi._mode = 'rb'
    fi._files = []
    result = fi._readline()
    assert result == b''
    fi.close()

def test_readline_text_empty_files_s19_2(monkeypatch):
    fi = fileinput.FileInput([])
    fi._mode = 'r'
    fi._files = []
    result = fi._readline()
    assert result == ''
    fi.close()

def test_readline_binary_stdin_s19_3(monkeypatch):
    fi = fileinput.FileInput([])
    fi._mode = 'rb'
    fi._files = ['-']
    fi._filename = '-'
    fi._encoding = None
    fi._errors = None
    fi._inplace = False
    fi._openhook = None
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None

    class FakeStdin:

        def __init__(self):
            self.buffer = self

        def readline(self):
            return b'hello\n'
    fake = FakeStdin()
    monkeypatch.setattr(sys, 'stdin', fake)
    result = fi._readline()
    assert result == b'hello\n'
    assert fi._isstdin is True
    assert fi._filename == '<stdin>'

def test_readline_text_stdin_s19_4(monkeypatch):
    fi = fileinput.FileInput([])
    fi._mode = 'r'
    fi._files = ['-']
    fi._filename = '-'
    fi._encoding = None
    fi._errors = None
    fi._inplace = False
    fi._openhook = None
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None

    class FakeStdin:

        def readline(self):
            return 'hello\n'
    fake = FakeStdin()
    monkeypatch.setattr(sys, 'stdin', fake)
    result = fi._readline()
    assert result == 'hello\n'
    assert fi._isstdin is True
    assert fi._filename == '<stdin>'

def test_readline_inplace_s19_5(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\nline2\n')
    fi = fileinput.FileInput([str(src)], inplace=True)
    fi._mode = 'r'
    fi._files = [str(src)]
    fi._filename = str(src)
    fi._encoding = None
    fi._errors = None
    fi._inplace = True
    fi._openhook = None
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._backupfilename == str(src) + '.bak'
        assert os.path.exists(fi._backupfilename)
        assert sys.stdout is fi._output
    finally:
        sys.stdout = old_stdout
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        if os.path.exists(str(src) + '.bak'):
            os.unlink(str(src) + '.bak')

def test_readline_inplace_fstat_oserror_s19_6(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    fi = fileinput.FileInput([str(src)], inplace=True)
    fi._mode = 'r'
    fi._files = [str(src)]
    fi._filename = str(src)
    fi._encoding = None
    fi._errors = None
    fi._inplace = True
    fi._openhook = None
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    real_fstat = os.fstat

    def fake_fstat(fd):
        raise OSError('boom')
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._output is not None
    finally:
        sys.stdout = old_stdout
        monkeypatch.setattr(os, 'fstat', real_fstat)
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        if os.path.exists(str(src) + '.bak'):
            os.unlink(str(src) + '.bak')

def test_readline_inplace_chmod_oserror_s19_7(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    fi = fileinput.FileInput([str(src)], inplace=True)
    fi._mode = 'r'
    fi._files = [str(src)]
    fi._filename = str(src)
    fi._encoding = None
    fi._errors = None
    fi._inplace = True
    fi._openhook = None
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    real_chmod = os.chmod

    def fake_chmod(path, mode):
        raise OSError('boom')
    monkeypatch.setattr(os, 'chmod', fake_chmod)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
    finally:
        sys.stdout = old_stdout
        monkeypatch.setattr(os, 'chmod', real_chmod)
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        if os.path.exists(str(src) + '.bak'):
            os.unlink(str(src) + '.bak')

def test_readline_openhook_no_encoding_s19_8(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    calls = []

    def hook(filename, mode):
        calls.append((filename, mode))
        return open(filename, mode)
    fi = fileinput.FileInput([str(src)], openhook=hook)
    fi._mode = 'r'
    fi._files = [str(src)]
    fi._filename = str(src)
    fi._encoding = None
    fi._errors = None
    fi._inplace = False
    fi._openhook = hook
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert calls == [(str(src), 'r')]
    finally:
        if fi._file is not None:
            fi._file.close()

def test_readline_openhook_with_encoding_s19_9(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    calls = []

    def hook(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return open(filename, mode, encoding=encoding, errors=errors)
    fi = fileinput.FileInput([str(src)], openhook=hook, encoding='utf-8')
    fi._mode = 'r'
    fi._files = [str(src)]
    fi._filename = str(src)
    fi._encoding = 'utf-8'
    fi._errors = None
    fi._inplace = False
    fi._openhook = hook
    fi._backup = '.bak'
    fi._write_mode = 'w'
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert calls == [(str(src), 'r', 'utf-8', None)]
    finally:
        if fi._file is not None:
            fi._file.close()

# === Segment 20 ===
import os
import sys
import pytest
import fileinput

def _make_fi(filename, mode='r', encoding=None, errors=None, inplace=False, openhook=None, backup='.bak', write_mode='w'):
    fi = fileinput.FileInput([filename], inplace=inplace, openhook=openhook, encoding=encoding, errors=errors)
    fi._mode = mode
    fi._files = [filename]
    fi._filename = filename
    fi._encoding = encoding
    fi._errors = errors
    fi._inplace = inplace
    fi._openhook = openhook
    fi._backup = backup
    fi._write_mode = write_mode
    fi._startlineno = 0
    fi._filelineno = 0
    fi._isstdin = False
    fi._backupfilename = 0
    fi._file = None
    fi._output = None
    fi._savestdout = None
    return fi

def test_inplace_backup_unlink_oserror_s20_1(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    backup = str(src) + '.bak'
    real_unlink = os.unlink

    def fake_unlink(path):
        if path == backup:
            raise OSError('boom')
        return real_unlink(path)
    monkeypatch.setattr(os, 'unlink', fake_unlink)
    fi = _make_fi(str(src), inplace=True)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._backupfilename == backup
        assert sys.stdout is fi._output
    finally:
        sys.stdout = old_stdout
        monkeypatch.setattr(os, 'unlink', real_unlink)
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        if os.path.exists(backup):
            os.unlink(backup)

def test_inplace_no_o_binary_s20_2(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    monkeypatch.delattr(os, 'O_BINARY', raising=False)
    fi = _make_fi(str(src), inplace=True)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._output is not None
    finally:
        sys.stdout = old_stdout
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        backup = str(src) + '.bak'
        if os.path.exists(backup):
            os.unlink(backup)

def test_inplace_chmod_oserror_branch_s20_3(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    real_chmod = os.chmod

    def fake_chmod(path, mode):
        raise OSError('boom')
    monkeypatch.setattr(os, 'chmod', fake_chmod)
    fi = _make_fi(str(src), inplace=True)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._output is not None
    finally:
        sys.stdout = old_stdout
        monkeypatch.setattr(os, 'chmod', real_chmod)
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        backup = str(src) + '.bak'
        if os.path.exists(backup):
            os.unlink(backup)

def test_inplace_fstat_oserror_branch_s20_4(monkeypatch, tmp_path):
    src = tmp_path / 'src.txt'
    src.write_text('line1\n')
    real_fstat = os.fstat

    def fake_fstat(fd):
        raise OSError('boom')
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    fi = _make_fi(str(src), inplace=True)
    old_stdout = sys.stdout
    try:
        result = fi._readline()
        assert result == 'line1\n'
        assert fi._output is not None
    finally:
        sys.stdout = old_stdout
        monkeypatch.setattr(os, 'fstat', real_fstat)
        if fi._output is not None:
            fi._output.close()
        if fi._file is not None:
            fi._file.close()
        backup = str(src) + '.bak'
        if os.path.exists(backup):
            os.unlink(backup)

# === Segment 21 ===
import os
import pytest
from fileinput import FileInput

def test_pathlike_files_s21_1(monkeypatch):

    class MyPath:

        def __fspath__(self):
            return 'somefile.txt'
    fi = FileInput(MyPath())
    assert fi._files == ('somefile.txt',)

def test_pathlike_files_cleanup_s21_2(monkeypatch):

    class MyPath:

        def __fspath__(self):
            return 'anotherfile.txt'
    fi = FileInput(MyPath())
    assert fi._files == ('anotherfile.txt',)
    assert isinstance(fi._files, tuple)

# === Segment 22 ===
import sys
import fileinput
import pytest

def test_test_function_basic_s22_1(tmp_path, monkeypatch, capsys):
    f = tmp_path / 'sample.txt'
    f.write_text('hello\nworld\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput.py', str(f)])
    fileinput._test()
    out = capsys.readouterr().out
    assert '1: ' in out
    assert 'hello' in out
    assert 'world' in out
    assert out.rstrip().endswith('[2]')
    assert fileinput._state is None or not fileinput._state._file

def test_test_function_crlf_and_firstline_s22_2(tmp_path, monkeypatch, capsys):
    f = tmp_path / 'crlf.txt'
    f.write_bytes(b'first\r\nsecond\r\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput.py', str(f)])
    fileinput._test()
    out = capsys.readouterr().out
    assert '*' in out
    assert 'first' in out
    assert 'second' in out
    assert fileinput._state is None or not fileinput._state._file

def test_test_function_inplace_and_backup_s22_3(tmp_path, monkeypatch, capsys):
    f = tmp_path / 'inplace.txt'
    f.write_text('alpha\nbeta\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput.py', '-i', '-b', '.bak', str(f)])
    fileinput._test()
    out = capsys.readouterr().out
    assert out.rstrip().endswith('[2]')
    backup = tmp_path / 'inplace.txt.bak'
    assert backup.exists()
    assert backup.read_text() == 'alpha\nbeta\n'
    rewritten = f.read_text()
    assert 'alpha' in rewritten
    assert 'beta' in rewritten
    assert fileinput._state is None or not fileinput._state._file

def test_test_function_inplace_no_backup_s22_4(tmp_path, monkeypatch, capsys):
    f = tmp_path / 'inplace2.txt'
    f.write_text('gamma\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput.py', '-i', str(f)])
    fileinput._test()
    out = capsys.readouterr().out
    assert out.rstrip().endswith('[1]')
    assert 'gamma' in f.read_text()
    assert fileinput._state is None or not fileinput._state._file

def test_test_function_multiple_files_s22_5(tmp_path, monkeypatch, capsys):
    f1 = tmp_path / 'a.txt'
    f2 = tmp_path / 'b.txt'
    f1.write_text('one\n')
    f2.write_text('two\n')
    monkeypatch.setattr(sys, 'argv', ['fileinput.py', str(f1), str(f2)])
    fileinput._test()
    out = capsys.readouterr().out
    assert 'one' in out
    assert 'two' in out
    assert fileinput._state is None or not fileinput._state._file
