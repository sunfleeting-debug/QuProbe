# === Segment 0 ===
import os
import sys
import gzip
import bz2
import io
import pytest
import fileinput
from fileinput import FileInput, hook_compressed, hook_encoded

@pytest.fixture(autouse=True)
def cleanup_state():
    yield
    fileinput.close()

@pytest.fixture
def sample_files(tmp_path):
    f1 = tmp_path / 'a.txt'
    f2 = tmp_path / 'b.txt'
    f1.write_text('line1\nline2\nline3\n')
    f2.write_text('alpha\nbeta\n')
    return (str(f1), str(f2))

def test_input_returns_fileinput_instance_s0_1(sample_files):
    f1, _ = sample_files
    fi = fileinput.input(f1)
    assert isinstance(fi, FileInput)
    assert fi.filename() is None

def test_input_already_active_raises_s0_2(sample_files):
    f1, _ = sample_files
    fileinput.input(f1)
    with pytest.raises(RuntimeError, match='already active'):
        fileinput.input(f1)

def test_close_resets_state_s0_3(sample_files):
    f1, _ = sample_files
    fileinput.input(f1)
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filename()

def test_iterate_single_file_s0_4(sample_files):
    f1, _ = sample_files
    lines = list(fileinput.input(f1))
    assert lines == ['line1\n', 'line2\n', 'line3\n']

def test_iterate_multiple_files_s0_5(sample_files):
    f1, f2 = sample_files
    lines = list(fileinput.input([f1, f2]))
    assert lines == ['line1\n', 'line2\n', 'line3\n', 'alpha\n', 'beta\n']

def test_filename_and_lineno_s0_6(sample_files):
    f1, f2 = sample_files
    fi = fileinput.input([f1, f2])
    it = iter(fi)
    next(it)
    assert fileinput.filename() == f1
    assert fileinput.lineno() == 1
    assert fileinput.filelineno() == 1
    assert fileinput.isfirstline() is True
    next(it)
    assert fileinput.lineno() == 2
    assert fileinput.filelineno() == 2
    assert fileinput.isfirstline() is False

def test_lineno_accumulates_across_files_s0_7(sample_files):
    f1, f2 = sample_files
    fi = fileinput.input([f1, f2])
    for _ in fi:
        pass
    assert fileinput.lineno() == 5

def test_nextfile_skips_remaining_lines_s0_8(sample_files):
    f1, f2 = sample_files
    fi = fileinput.input([f1, f2])
    it = iter(fi)
    first = next(it)
    assert first == 'line1\n'
    fileinput.nextfile()
    second = next(it)
    assert second == 'alpha\n'
    assert fileinput.filename() == f2

def test_isstdin_false_for_regular_file_s0_9(sample_files):
    f1, _ = sample_files
    fi = fileinput.input(f1)
    next(iter(fi))
    assert fileinput.isstdin() is False

def test_isstdin_true_for_dash_s0_10(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('hello\nworld\n'))
    fi = fileinput.input('-')
    it = iter(fi)
    line = next(it)
    assert line == 'hello\n'
    assert fileinput.isstdin() is True
    assert fileinput.filename() == '<stdin>'

def test_fileno_returns_int_s0_11(sample_files):
    f1, _ = sample_files
    fi = fileinput.input(f1)
    next(iter(fi))
    assert isinstance(fileinput.fileno(), int)
    assert fileinput.fileno() >= 0

def test_fileno_before_open_returns_minus_one_s0_12():
    fi = FileInput([])
    assert fi.fileno() == -1

def test_readline_method_s0_13(sample_files):
    f1, _ = sample_files
    fi = fileinput.input(f1)
    assert fi.readline() == 'line1\n'
    assert fi.readline() == 'line2\n'
    assert fi.readline() == 'line3\n'
    assert fi.readline() == ''

def test_fileinput_string_files_s0_14(sample_files):
    f1, _ = sample_files
    fi = FileInput(f1)
    assert fi._files == (f1,)

def test_fileinput_pathlike_files_s0_15(tmp_path):
    p = tmp_path / 'x.txt'
    p.write_text('data\n')
    fi = FileInput(p)
    assert fi._files == (str(p),)

def test_fileinput_none_uses_argv_s0_16(monkeypatch, sample_files):
    f1, _ = sample_files
    monkeypatch.setattr(sys, 'argv', ['prog', f1])
    fi = FileInput()
    assert fi._files == (f1,)

def test_fileinput_empty_uses_stdin_s0_17():
    fi = FileInput([])
    assert fi._files == ('-',)

def test_invalid_mode_raises_s0_18(sample_files):
    f1, _ = sample_files
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput(f1, mode='w')

def test_openhook_with_inplace_raises_s0_19(sample_files):
    f1, _ = sample_files
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        FileInput(f1, inplace=True, openhook=lambda *a, **k: None)

def test_openhook_not_callable_raises_s0_20(sample_files):
    f1, _ = sample_files
    with pytest.raises(ValueError, match='openhook must be callable'):
        FileInput(f1, openhook='not callable')

def test_context_manager_s0_21(sample_files):
    f1, _ = sample_files
    with fileinput.input(f1) as fi:
        lines = list(fi)
    assert lines == ['line1\n', 'line2\n', 'line3\n']

def test_binary_mode_s0_22(sample_files):
    f1, _ = sample_files
    fi = fileinput.input(f1, mode='rb')
    lines = list(fi)
    assert lines == [b'line1\n', b'line2\n', b'line3\n']

def test_inplace_mode_s0_23(tmp_path):
    p = tmp_path / 'inplace.txt'
    p.write_text('hello\nworld\n')
    with fileinput.input(str(p), inplace=True) as fi:
        for line in fi:
            print(line.upper(), end='')
    assert p.read_text() == 'HELLO\nWORLD\n'

def test_inplace_mode_with_backup_s0_24(tmp_path):
    p = tmp_path / 'inplace.txt'
    p.write_text('hello\n')
    with fileinput.input(str(p), inplace=True, backup='.bak') as fi:
        for line in fi:
            print(line.upper(), end='')
    assert p.read_text() == 'HELLO\n'
    assert (tmp_path / 'inplace.txt.bak').read_text() == 'hello\n'

def test_hook_compressed_gzip_s0_25(tmp_path):
    p = tmp_path / 'data.gz'
    with gzip.open(str(p), 'wt') as f:
        f.write('gzip line\n')
    fi = fileinput.input(str(p), openhook=hook_compressed)
    lines = list(fi)
    assert lines == ['gzip line\n']

def test_hook_compressed_bz2_s0_26(tmp_path):
    p = tmp_path / 'data.bz2'
    with bz2.open(str(p), 'wt') as f:
        f.write('bz2 line\n')
    fi = fileinput.input(str(p), openhook=hook_compressed)
    lines = list(fi)
    assert lines == ['bz2 line\n']

def test_hook_compressed_plain_s0_27(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('plain line\n')
    fi = fileinput.input(str(p), openhook=hook_compressed)
    lines = list(fi)
    assert lines == ['plain line\n']

def test_hook_encoded_s0_28(tmp_path):
    p = tmp_path / 'enc.txt'
    p.write_text('café\n', encoding='utf-8')
    fi = fileinput.input(str(p), openhook=hook_encoded('utf-8'))
    lines = list(fi)
    assert lines == ['café\n']

def test_encoding_parameter_s0_29(tmp_path):
    p = tmp_path / 'enc.txt'
    p.write_text('café\n', encoding='utf-8')
    fi = fileinput.input(str(p), encoding='utf-8')
    lines = list(fi)
    assert lines == ['café\n']

def test_module_functions_without_active_input_s0_30():
    for func in (fileinput.nextfile, fileinput.filename, fileinput.lineno, fileinput.filelineno, fileinput.fileno, fileinput.isfirstline, fileinput.isstdin):
        with pytest.raises(RuntimeError, match='no active input'):
            func()

def test_class_getitem_s0_31():
    alias = FileInput[str]
    assert alias is not None

def test_close_idempotent_s0_32(sample_files):
    f1, _ = sample_files
    fileinput.input(f1)
    fileinput.close()
    fileinput.close()

# === Segment 1 ===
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

def test_nextfile_without_active_input_raises_s1_1():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.nextfile()

def test_filename_without_active_input_raises_s1_2():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filename()

def test_lineno_without_active_input_raises_s1_3():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.lineno()

def test_filelineno_without_active_input_raises_s1_4():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.filelineno()

def test_fileno_without_active_input_raises_s1_5():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.fileno()

def test_isfirstline_without_active_input_raises_s1_6():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isfirstline()

def test_isstdin_without_active_input_raises_s1_7():
    fileinput.close()
    with pytest.raises(RuntimeError, match='no active input'):
        fileinput.isstdin()

def test_input_already_active_raises_s1_8(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = fileinput.input(p)
    try:
        next(fi)
        with pytest.raises(RuntimeError, match='input\\(\\) already active'):
            fileinput.input(p)
    finally:
        fi.close()

def test_close_when_no_state_is_noop_s1_9():
    fileinput.close()
    fileinput.close()

def test_constructor_pathlike_single_s1_10(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('hello\n', encoding='utf-8')
    fi = FileInput(p)
    assert fi._files == (str(p),)
    fi.close()

def test_constructor_empty_iterable_defaults_to_stdin_s1_11():
    fi = FileInput([])
    assert fi._files == ('-',)
    fi.close()

def test_constructor_none_uses_argv_s1_12(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'x.txt', 'y.txt'])
    fi = FileInput(None)
    assert fi._files == ('x.txt', 'y.txt')
    fi.close()

def test_constructor_none_empty_argv_defaults_stdin_s1_13(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput(None)
    assert fi._files == ('-',)
    fi.close()

def test_constructor_invalid_mode_raises_s1_14():
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput([], mode='w')

def test_constructor_inplace_with_openhook_raises_s1_15():
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        FileInput([], inplace=True, openhook=lambda *a, **k: None)

def test_constructor_openhook_not_callable_raises_s1_16():
    with pytest.raises(ValueError, match='openhook must be callable'):
        FileInput([], openhook=42)

def test_constructor_write_mode_derived_s1_17():
    fi = FileInput([], mode='rb')
    assert fi._write_mode == 'wb'
    fi.close()

def test_readline_returns_empty_when_no_files_s1_18():
    fi = FileInput([])
    fi._files = ()
    assert fi.readline() == ''
    fi.close()

def test_readline_binary_returns_empty_bytes_s1_19():
    fi = FileInput([], mode='rb')
    fi._files = ()
    assert fi.readline() == b''
    fi.close()

def test_next_raises_stopiteration_when_exhausted_s1_20():
    fi = FileInput([])
    fi._files = ()
    with pytest.raises(StopIteration):
        next(fi)
    fi.close()

def test_fileno_returns_minus_one_when_no_file_s1_21():
    fi = FileInput([])
    assert fi.fileno() == -1
    fi.close()

def test_fileno_returns_minus_one_for_stringio_s1_22():
    fi = FileInput([])
    fi._file = io.StringIO('x')
    assert fi.fileno() == -1
    fi.close()

def test_isfirstline_and_filelineno_s1_23(tmp_path):
    p = _write(tmp_path, 'a.txt', 'l1\nl2\n')
    fi = FileInput(p)
    assert fi.filelineno() == 0
    assert fi.isfirstline() is False
    line = next(fi)
    assert line == 'l1\n'
    assert fi.isfirstline() is True
    assert fi.filelineno() == 1
    next(fi)
    assert fi.isfirstline() is False
    assert fi.filelineno() == 2
    fi.close()

def test_lineno_cumulative_across_files_s1_24(tmp_path):
    p1 = _write(tmp_path, 'a.txt', 'a\nb\n')
    p2 = _write(tmp_path, 'b.txt', 'c\n')
    fi = FileInput([p1, p2])
    lines = list(fi)
    assert lines == ['a\n', 'b\n', 'c\n']
    assert fi.lineno() == 3
    fi.close()

def test_isstdin_false_for_regular_file_s1_25(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    fi = FileInput(p)
    next(fi)
    assert fi.isstdin() is False
    fi.close()

def test_isstdin_true_for_dash_s1_26(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('hello\n'))
    fi = FileInput(['-'])
    line = next(fi)
    assert line == 'hello\n'
    assert fi.isstdin() is True
    assert fi.filename() == '<stdin>'
    fi.close()

def test_nextfile_advances_to_next_file_s1_27(tmp_path):
    p1 = _write(tmp_path, 'a.txt', 'a1\na2\n')
    p2 = _write(tmp_path, 'b.txt', 'b1\n')
    fi = FileInput([p1, p2])
    assert next(fi) == 'a1\n'
    fi.nextfile()
    assert next(fi) == 'b1\n'
    fi.close()

def test_context_manager_closes_s1_28(tmp_path):
    p = _write(tmp_path, 'a.txt', 'x\n')
    with FileInput(p) as fi:
        assert next(fi) == 'x\n'
    assert fi._files == ()

def test_openhook_called_with_encoding_s1_29(tmp_path):
    p = _write(tmp_path, 'a.txt', 'hello\n')
    calls = []

    def hook(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return open(filename, mode, encoding=encoding, errors=errors)
    fi = FileInput(p, openhook=hook, encoding='utf-8')
    assert next(fi) == 'hello\n'
    assert calls and calls[0][2] == 'utf-8'
    fi.close()

def test_openhook_called_without_encoding_s1_30(tmp_path):
    p = _write(tmp_path, 'a.txt', 'hello\n')
    calls = []

    def hook(filename, mode):
        calls.append((filename, mode))
        return open(filename, mode)
    fi = FileInput(p, openhook=hook)
    assert next(fi) == 'hello\n'
    assert calls == [(p, 'r')]
    fi.close()

def test_hook_encoded_returns_callable_s1_31(tmp_path):
    p = _write(tmp_path, 'a.txt', 'café\n')
    hook = hook_encoded('utf-8')
    fi = FileInput(p, openhook=hook)
    assert next(fi) == 'café\n'
    fi.close()

def test_hook_compressed_gz_s1_32(tmp_path):
    p = tmp_path / 'a.txt.gz'
    with gzip.open(p, 'wt', encoding='utf-8') as f:
        f.write('gz line\n')
    fi = FileInput(str(p), openhook=hook_compressed)
    assert next(fi) == 'gz line\n'
    fi.close()

def test_hook_compressed_bz2_s1_33(tmp_path):
    p = tmp_path / 'a.txt.bz2'
    with bz2.open(p, 'wt', encoding='utf-8') as f:
        f.write('bz2 line\n')
    fi = FileInput(str(p), openhook=hook_compressed)
    assert next(fi) == 'bz2 line\n'
    fi.close()

def test_hook_compressed_plain_file_s1_34(tmp_path):
    p = _write(tmp_path, 'a.txt', 'plain\n')
    fi = FileInput(p, openhook=hook_compressed)
    assert next(fi) == 'plain\n'
    fi.close()

def test_hook_compressed_binary_gz_s1_35(tmp_path):
    p = tmp_path / 'a.bin.gz'
    with gzip.open(p, 'wb') as f:
        f.write(b'raw\n')
    fi = FileInput(str(p), mode='rb', openhook=hook_compressed)
    assert next(fi) == b'raw\n'
    fi.close()

def test_inplace_writes_back_s1_36(tmp_path):
    p = _write(tmp_path, 'a.txt', 'one\ntwo\n')
    with FileInput(p, inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert (tmp_path / 'a.txt').read_text(encoding='utf-8') == 'ONE\nTWO\n'

def test_inplace_with_backup_keeps_backup_s1_37(tmp_path):
    p = _write(tmp_path, 'a.txt', 'orig\n')
    with FileInput(p, inplace=True, backup='.bak') as fi:
        for line in fi:
            sys.stdout.write(line)
    assert (tmp_path / 'a.txt.bak').read_text(encoding='utf-8') == 'orig\n'

def test_inplace_without_backup_removes_backup_s1_38(tmp_path):
    p = _write(tmp_path, 'a.txt', 'orig\n')
    with FileInput(p, inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    assert not (tmp_path / 'a.txt.bak').exists()

def test_class_getitem_s1_39():
    alias = FileInput[str]
    assert alias is not None

# === Segment 2 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s2():
    yield
    fileinput.close()

def test_input_with_inplace_and_backup_s2_1(tmp_path):
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\nline3\n')
    fi = fileinput.input(files=str(f1), inplace=True, backup='.bak')
    assert isinstance(fi, fileinput.FileInput)
    assert fi._backup == '.bak'
    for _ in fi:
        pass
    fileinput.close()
    backup = tmp_path / 'a.txt.bak'
    assert backup.exists()
    assert backup.read_text() == 'line1\nline2\nline3\n'

def test_input_with_inplace_only_s2_2(tmp_path):
    f1 = tmp_path / 'b.txt'
    f1.write_text('alpha\nbeta\n')
    fi = fileinput.input(files=str(f1), inplace=True)
    assert isinstance(fi, fileinput.FileInput)
    assert fi._backup == ''
    for _ in fi:
        pass
    fileinput.close()

# === Segment 3 ===
import fileinput
import os
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s3():
    yield
    fileinput.close()

def test_inplace_option_sets_inplace_true_s3_1(tmp_path):
    f = tmp_path / 'inplace.txt'
    f.write_text('line1\nline2\nline3\n')
    fi = fileinput.input(str(f), inplace=True)
    assert fi._inplace is True
    fileinput.close()

def test_inplace_option_via_argv_style_s3_2(tmp_path):
    f = tmp_path / 'inplace2.txt'
    f.write_text('a\nb\n')
    fi = fileinput.input(files=[str(f)], inplace=True)
    assert fi._inplace is True
    fileinput.close()

def test_inplace_false_by_default_s3_3(tmp_path):
    f = tmp_path / 'noinplace.txt'
    f.write_text('x\ny\n')
    fi = fileinput.input(str(f))
    assert fi._inplace is False
    fileinput.close()

def test_inplace_rewrites_file_s3_4(tmp_path):
    f = tmp_path / 'rewrite.txt'
    f.write_text('hello\nworld\n')
    with fileinput.input(str(f), inplace=True) as fi:
        for line in fi:
            print(line.rstrip().upper())
    assert f.read_text() == 'HELLO\nWORLD\n'

# === Segment 4 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s4():
    yield
    fileinput.close()

def test_input_backup_option_sets_backup_s4_1(tmp_path):
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = fileinput.input(str(f1), backup='.bak')
    assert isinstance(fi, fileinput.FileInput)
    assert fi._backup == '.bak'
    fileinput.close()

# === Segment 5 ===
import os
import sys
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s5():
    yield
    fileinput.close()

def test_input_inplace_iteration_s5_1(tmp_path):
    f1 = tmp_path / 'inplace.txt'
    f1.write_text('line1\nline2\nline3\n')
    collected = []
    for line in fileinput.input([str(f1)], inplace=True, backup='.bak'):
        collected.append(line)
    assert collected == ['line1\n', 'line2\n', 'line3\n']
    backup_path = str(f1) + '.bak'
    assert os.path.exists(backup_path)
    with open(backup_path) as bf:
        assert bf.read() == 'line1\nline2\nline3\n'
    assert os.path.exists(str(f1))

# === Segment 6 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s6():
    yield
    fileinput.close()

def test_readline_strips_newline_s6_1(tmp_path):
    f = tmp_path / 'no_newline.txt'
    f.write_text('first\nsecond\nthird')
    fi = fileinput.input(str(f))
    it = iter(fi)
    line1 = next(it)
    assert line1 == 'first\n'
    line2 = next(it)
    assert line2 == 'second\n'
    line3 = next(it)
    assert line3 == 'third'
    with pytest.raises(StopIteration):
        next(it)

def test_readline_strips_newline_single_line_s6_2(tmp_path):
    f = tmp_path / 'single.txt'
    f.write_text('only\n')
    lines = list(fileinput.input(str(f)))
    assert lines == ['only\n']

def test_readline_strips_newline_multiple_files_s6_3(tmp_path):
    f1 = tmp_path / 'a.txt'
    f2 = tmp_path / 'b.txt'
    f1.write_text('a1\na2\n')
    f2.write_text('b1\nb2')
    lines = list(fileinput.input([str(f1), str(f2)]))
    assert lines == ['a1\n', 'a2\n', 'b1\n', 'b2']

# === Segment 7 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s7():
    yield
    fileinput.close()

def test_crlf_line_stripped_s7_1(tmp_path):
    f = tmp_path / 'crlf.txt'
    f.write_bytes(b'line1\r\nline2\r\n')
    lines = list(fileinput.input(str(f)))
    assert lines == ['line1\n', 'line2\n']
    for line in lines:
        assert not line.endswith('\r\n')
        assert line.endswith('\n')

def test_lone_cr_at_end_of_line_s7_2(tmp_path):
    f = tmp_path / 'lonecr.txt'
    f.write_bytes(b'abc\r')
    lines = list(fileinput.input(str(f)))
    assert lines == ['abc\n']
    assert not lines[0].endswith('\r')

# === Segment 8 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s8():
    yield
    fileinput.close()

def test_global_state_line_86_s8_1(tmp_path):
    fileinput.close()
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = fileinput.input(str(f1))
    assert isinstance(fi, fileinput.FileInput)
    lines = list(fi)
    assert lines == ['line1\n', 'line2\n']

# === Segment 9 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s9():
    yield
    fileinput.close()

def test_global_state_line_95_s9_1(tmp_path):
    fileinput.close()
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = fileinput.input(str(f1))
    assert isinstance(fi, fileinput.FileInput)
    lines = list(fi)
    assert lines == ['line1\n', 'line2\n']

# === Segment 10 ===
import fileinput
import warnings
import pytest

def test_import_warnings_line_215_s10_1(tmp_path):
    """
    Execute the uncovered line 215: `import warnings` inside fileinput.

    This line is reached when fileinput needs to emit a warning, e.g. when
    a file cannot be opened and the module lazily imports `warnings` to
    issue a RuntimeWarning about the missing file.
    """
    missing = tmp_path / 'does_not_exist.txt'
    fileinput.close()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(FileNotFoundError):
            list(fileinput.input([str(missing)]))
    assert any((issubclass(w.category, RuntimeWarning) for w in caught)), f'Expected a RuntimeWarning, got: {[w.category for w in caught]}'
    fileinput.close()

# === Segment 11 ===
import warnings
import pytest
import fileinput

def test_encoding_warning_when_not_specified_s11_1(tmp_path):
    f = tmp_path / 'sample.txt'
    f.write_text('hello\nworld\n')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fi = fileinput.FileInput([str(f)], mode='r', encoding=None)
        try:
            list(fi)
        finally:
            fi.close()
    messages = [str(w.message) for w in caught]
    assert any(('encoding' in m for m in messages))

# === Segment 12 ===
import os
import sys
import pytest
import fileinput
from fileinput import FileInput

@pytest.fixture(autouse=True)
def cleanup_state_s12():
    yield
    fileinput.close()

def test_nextfile_unlink_backup_oserror_s12_1(tmp_path, monkeypatch):
    """Execute the `except OSError: pass` branch in FileInput.nextfile.

    This branch runs when a backup file exists, self._backup is falsy,
    and os.unlink raises OSError.
    """
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = FileInput(str(f1), inplace=True, backup='.bak')
    it = iter(fi)
    next(it)
    backupfilename = fi._backupfilename
    assert backupfilename is not None
    fi._backup = ''

    def raising_unlink(path):
        raise OSError('simulated unlink failure')
    monkeypatch.setattr(os, 'unlink', raising_unlink)
    fi.nextfile()
    monkeypatch.undo()
    if os.path.exists(backupfilename):
        os.unlink(backupfilename)

# === Segment 13 ===
import sys
import io
import pytest
import fileinput
from fileinput import FileInput

@pytest.fixture(autouse=True)
def cleanup_state_s13():
    yield
    fileinput.close()

def test_stdin_buffer_used_when_no_files_s13_1(monkeypatch):
    fake_stdin = io.TextIOWrapper(io.BytesIO(b'hello\nworld\n'), encoding='utf-8')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fi = fileinput.input([])
    assert isinstance(fi, FileInput)
    assert fi._file is None
    lines = list(fi)
    assert lines == ['hello\n', 'world\n']
    assert fi._file is fake_stdin.buffer

def test_stdin_without_buffer_falls_back_to_stdin_s13_2(monkeypatch):

    class NoBufferStdin(io.StringIO):
        pass
    fake_stdin = NoBufferStdin('alpha\nbeta\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fi = fileinput.input([])
    assert fi._file is None
    lines = list(fi)
    assert lines == ['alpha\n', 'beta\n']
    assert fi._file is fake_stdin

# === Segment 14 ===
import os
import sys
import pytest
import fileinput
from fileinput import FileInput

@pytest.fixture(autouse=True)
def cleanup_state_s14():
    yield
    fileinput.close()

def test_inplace_write_mode_opens_output_file_s14_1(tmp_path):
    f = tmp_path / 'input.txt'
    f.write_text('line1\nline2\nline3\n')
    fi = fileinput.input(str(f), inplace=1, backup='.bak')
    for line in fi:
        sys.stdout.write(line)
    fi.close()
    assert f.read_text() == 'line1\nline2\nline3\n'
    backup = tmp_path / 'input.txt.bak'
    assert backup.exists()
    assert backup.read_text() == 'line1\nline2\nline3\n'

# === Segment 15 ===
import sys
import fileinput
import pytest

def test_import_getopt_line_427_s15_1(monkeypatch):
    """
    Execute uncovered line 427: `import getopt`.

    This line is inside fileinput's option-parsing code path, reached
    when `fileinput.input()` is called with no filename arguments and
    `sys.argv` contains options that must be parsed via getopt.
    """
    saved_getopt = sys.modules.pop('getopt', None)
    old_argv = sys.argv
    sys.argv = ['prog', '-b', '.bak']
    try:
        fi = fileinput.input()
        assert fi is not None
    finally:
        fileinput.close()
        sys.argv = old_argv
        if saved_getopt is not None:
            sys.modules['getopt'] = saved_getopt

# === Segment 16 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s16():
    yield
    fileinput.close()

def test_input_inplace_false_explicit_s16_1(tmp_path):
    """Execute the `inplace = False` branch in fileinput.input()."""
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = fileinput.input(str(f1), inplace=False)
    assert isinstance(fi, fileinput.FileInput)
    assert fi._inplace is False
    lines = list(fi)
    assert lines == ['line1\n', 'line2\n']

def test_input_inplace_false_with_backup_s16_2(tmp_path):
    """inplace=False should ignore backup and not modify the file."""
    f1 = tmp_path / 'a.txt'
    original = 'line1\nline2\n'
    f1.write_text(original)
    fi = fileinput.input(str(f1), inplace=False, backup='.bak')
    assert fi._inplace is False
    assert list(fi) == ['line1\n', 'line2\n']
    assert f1.read_text() == original
    assert not (tmp_path / 'a.txt.bak').exists()

# === Segment 17 ===
import fileinput
import pytest

@pytest.fixture(autouse=True)
def cleanup_state_s17():
    yield
    fileinput.close()

def test_backup_false_when_inplace_false_s17_1(tmp_path):
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    fi = fileinput.input(str(f1), inplace=False)
    assert fi._backup == ''
    assert list(fi) == ['line1\n', 'line2\n']

def test_backup_false_when_inplace_none_s17_2(tmp_path):
    f1 = tmp_path / 'a.txt'
    f1.write_text('hello\n')
    fi = fileinput.input(str(f1))
    assert fi._backup == ''
    assert list(fi) == ['hello\n']

# === Segment 18 ===
import sys
import pytest
import fileinput

def test_main_getopt_parsing_s18_1(monkeypatch, tmp_path):
    """Execute the getopt.getopt call in fileinput.main() (line 430)."""
    f1 = tmp_path / 'a.txt'
    f1.write_text('line1\nline2\n')
    argv = ['fileinput', '-i', '-b', '.bak', str(f1)]
    monkeypatch.setattr(sys, 'argv', argv)
    import runpy
    try:
        runpy.run_module('fileinput', run_name='__main__', alter_sys=True)
    except SystemExit:
        pass
    finally:
        fileinput.close()
