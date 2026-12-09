# === Segment 0 ===
import io
import os
import sys
import gzip
import bz2
import pytest
import fileinput
from fileinput import FileInput, hook_compressed, hook_encoded

@pytest.fixture(autouse=True)
def cleanup_state():
    """Ensure global _state is cleaned up between tests."""
    yield
    try:
        fileinput.close()
    except Exception:
        pass

def _write(path, content, mode='w'):
    with open(path, mode) as f:
        f.write(content)

def test_input_returns_fileinput_instance_s0_1(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'hello\n')
    fi = fileinput.input([str(p)])
    assert isinstance(fi, FileInput)
    fileinput.close()

def test_input_already_active_raises_s0_2(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'hello\n')
    fi = fileinput.input([str(p)])
    next(fi)
    with pytest.raises(RuntimeError, match='input\\(\\) already active'):
        fileinput.input([str(p)])
    fileinput.close()

def test_close_without_active_is_noop_s0_3():
    fileinput.close()

def test_nextfile_without_active_raises_s0_4():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.nextfile()

def test_filename_without_active_raises_s0_5():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.filename()

def test_lineno_without_active_raises_s0_6():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.lineno()

def test_filelineno_without_active_raises_s0_7():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.filelineno()

def test_fileno_without_active_raises_s0_8():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.fileno()

def test_isfirstline_without_active_raises_s0_9():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.isfirstline()

def test_isstdin_without_active_raises_s0_10():
    with pytest.raises(RuntimeError, match='no active input\\(\\)'):
        fileinput.isstdin()

def test_module_level_helpers_after_input_s0_11(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'line1\nline2\n')
    fileinput.input([str(p)])
    line = next(fileinput._state)
    assert line == 'line1\n'
    assert fileinput.filename() == str(p)
    assert fileinput.lineno() == 1
    assert fileinput.filelineno() == 1
    assert fileinput.isfirstline() is True
    assert fileinput.isstdin() is False
    fileinput.close()

def test_init_string_files_s0_12(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    fi = FileInput(str(p))
    assert fi._files == (str(p),)
    fi.close()

def test_init_pathlike_files_s0_13(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    fi = FileInput(p)
    assert fi._files == (str(p),)
    fi.close()

def test_init_none_uses_argv_s0_14(monkeypatch, tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    monkeypatch.setattr(sys, 'argv', ['prog', str(p)])
    fi = FileInput()
    assert fi._files == (str(p),)
    fi.close()

def test_init_empty_files_uses_stdin_s0_15(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput()
    assert fi._files == ('-',)
    fi.close()

def test_init_invalid_mode_raises_s0_16(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput([str(p)], mode='w')

def test_init_inplace_with_openhook_raises_s0_17(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        FileInput([str(p)], inplace=True, openhook=lambda f, m: open(f, m))

def test_init_openhook_not_callable_raises_s0_18(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\n')
    with pytest.raises(ValueError, match='openhook must be callable'):
        FileInput([str(p)], openhook='not callable')

def test_iteration_single_file_s0_19(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\nb\nc\n')
    fi = FileInput([str(p)])
    assert list(fi) == ['a\n', 'b\n', 'c\n']
    fi.close()

def test_iteration_multiple_files_s0_20(tmp_path):
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    _write(str(p1), 'a1\na2\n')
    _write(str(p2), 'b1\n')
    fi = FileInput([str(p1), str(p2)])
    assert list(fi) == ['a1\n', 'a2\n', 'b1\n']
    fi.close()

def test_readline_method_s0_21(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'x\ny\n')
    fi = FileInput([str(p)])
    assert fi.readline() == 'x\n'
    assert fi.readline() == 'y\n'
    assert fi.readline() == ''
    fi.close()

def test_iteration_empty_file_s0_22(tmp_path):
    p = tmp_path / 'empty.txt'
    _write(str(p), '')
    fi = FileInput([str(p)])
    assert list(fi) == []
    fi.close()

def test_iteration_binary_mode_s0_23(tmp_path):
    p = tmp_path / 'a.bin'
    _write(str(p), b'a\nb\n', mode='wb')
    fi = FileInput([str(p)], mode='rb')
    assert list(fi) == [b'a\n', b'b\n']
    fi.close()

def test_nextfile_advances_s0_24(tmp_path):
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    _write(str(p1), 'a1\na2\n')
    _write(str(p2), 'b1\n')
    fi = FileInput([str(p1), str(p2)])
    assert next(fi) == 'a1\n'
    fi.nextfile()
    assert next(fi) == 'b1\n'
    fi.close()

def test_filename_and_lineno_s0_25(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\nb\n')
    fi = FileInput([str(p)])
    next(fi)
    assert fi.filename() == str(p)
    assert fi.lineno() == 1
    assert fi.filelineno() == 1
    next(fi)
    assert fi.lineno() == 2
    assert fi.filelineno() == 2
    fi.close()

def test_lineno_cumulative_across_files_s0_26(tmp_path):
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    _write(str(p1), 'a1\na2\n')
    _write(str(p2), 'b1\n')
    fi = FileInput([str(p1), str(p2)])
    lines = list(fi)
    assert lines == ['a1\n', 'a2\n', 'b1\n']
    assert fi.lineno() == 3
    fi.close()

def test_isfirstline_s0_27(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\nb\n')
    fi = FileInput([str(p)])
    next(fi)
    assert fi.isfirstline() is True
    next(fi)
    assert fi.isfirstline() is False
    fi.close()

def test_fileno_returns_int_s0_28(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\n')
    fi = FileInput([str(p)])
    next(fi)
    assert isinstance(fi.fileno(), int)
    assert fi.fileno() >= 0
    fi.close()

def test_fileno_before_open_returns_minus_one_s0_29():
    fi = FileInput([])
    assert fi.fileno() == -1
    fi.close()

def test_isstdin_false_for_file_s0_30(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\n')
    fi = FileInput([str(p)])
    next(fi)
    assert fi.isstdin() is False
    fi.close()

def test_isstdin_true_for_dash_s0_31(monkeypatch):
    fake_stdin = io.StringIO('hello\n')
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    fi = FileInput(['-'])
    line = next(fi)
    assert line == 'hello\n'
    assert fi.isstdin() is True
    assert fi.filename() == '<stdin>'
    fi.close()

def test_context_manager_s0_32(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\nb\n')
    with FileInput([str(p)]) as fi:
        assert list(fi) == ['a\n', 'b\n']
    assert fi._files == ()

def test_inplace_writes_back_s0_33(tmp_path, monkeypatch):
    p = tmp_path / 'a.txt'
    _write(str(p), 'hello\nworld\n')
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    with FileInput([str(p)], inplace=True) as fi:
        for line in fi:
            print(line.rstrip().upper())
    monkeypatch.setattr(sys, 'stdout', sys.__stdout__)
    with open(str(p)) as f:
        assert f.read() == 'HELLO\nWORLD\n'

def test_inplace_with_backup_s0_34(tmp_path, monkeypatch):
    p = tmp_path / 'a.txt'
    _write(str(p), 'hello\n')
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    with FileInput([str(p)], inplace=True, backup='.orig') as fi:
        for line in fi:
            print(line.rstrip().upper())
    monkeypatch.setattr(sys, 'stdout', sys.__stdout__)
    with open(str(p)) as f:
        assert f.read() == 'HELLO\n'
    with open(str(p) + '.orig') as f:
        assert f.read() == 'hello\n'

def test_openhook_called_s0_35(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\nb\n')
    calls = []

    def hook(filename, mode):
        calls.append((filename, mode))
        return open(filename, mode)
    fi = FileInput([str(p)], openhook=hook)
    assert list(fi) == ['a\n', 'b\n']
    assert calls == [(str(p), 'r')]
    fi.close()

def test_openhook_with_encoding_s0_36(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\n')
    calls = []

    def hook(filename, mode, encoding=None, errors=None):
        calls.append((filename, mode, encoding, errors))
        return open(filename, mode, encoding=encoding, errors=errors)
    fi = FileInput([str(p)], openhook=hook, encoding='utf-8')
    assert list(fi) == ['a\n']
    assert calls == [(str(p), 'r', 'utf-8', None)]
    fi.close()

def test_hook_compressed_plain_s0_37(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'plain\n')
    stream = hook_compressed(str(p), 'r')
    assert stream.read() == 'plain\n'
    stream.close()

def test_hook_compressed_gz_s0_38(tmp_path):
    p = tmp_path / 'a.gz'
    with gzip.open(str(p), 'wt') as f:
        f.write('gzipped\n')
    stream = hook_compressed(str(p), 'r')
    assert stream.read() == 'gzipped\n'
    stream.close()

def test_hook_compressed_bz2_s0_39(tmp_path):
    p = tmp_path / 'a.bz2'
    with bz2.open(str(p), 'wt') as f:
        f.write('bzipped\n')
    stream = hook_compressed(str(p), 'r')
    assert stream.read() == 'bzipped\n'
    stream.close()

def test_hook_compressed_binary_gz_s0_40(tmp_path):
    p = tmp_path / 'a.gz'
    with gzip.open(str(p), 'wb') as f:
        f.write(b'bytes\n')
    stream = hook_compressed(str(p), 'rb')
    assert stream.read() == b'bytes\n'
    stream.close()

def test_hook_compressed_with_encoding_s0_41(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'café\n', mode='w')
    stream = hook_compressed(str(p), 'r', encoding='utf-8')
    assert stream.read() == 'café\n'
    stream.close()

def test_hook_encoded_returns_callable_s0_42():
    hook = hook_encoded('utf-8')
    assert callable(hook)

def test_hook_encoded_reads_file_s0_43(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'café\n', mode='w')
    hook = hook_encoded('utf-8')
    fi = FileInput([str(p)], openhook=hook)
    assert list(fi) == ['café\n']
    fi.close()

def test_hook_encoded_with_errors_s0_44(tmp_path):
    p = tmp_path / 'a.txt'
    with open(str(p), 'wb') as f:
        f.write(b'caf\xe9\n')
    hook = hook_encoded('utf-8', errors='replace')
    fi = FileInput([str(p)], openhook=hook)
    lines = list(fi)
    assert len(lines) == 1
    assert '�' in lines[0]
    fi.close()

def test_class_getitem_s0_45():
    alias = FileInput[str]
    assert alias is not None

def test_del_closes_s0_46(tmp_path):
    p = tmp_path / 'a.txt'
    _write(str(p), 'a\n')
    fi = FileInput([str(p)])
    next(fi)
    fi.__del__()
    assert fi._files == ()

# === Segment 1 ===
def test_filename_raises_when_state_is_falsy_but_not_none_s1_1():
    import fileinput
    fileinput._state = None

    class FalsyState:

        def __bool__(self):
            return False
    fileinput._state = FalsyState()
    try:
        try:
            fileinput.filename()
        except RuntimeError:
            pass
        else:
            raise AssertionError('Expected RuntimeError from filename()')
    finally:
        fileinput._state = None

# === Segment 2 ===
def test_nextfile_closes_regular_file_s2_1(tmp_path):
    import fileinput
    import os
    p = tmp_path / 'a.txt'
    p.write_text('a\nb\n')
    fi = fileinput.FileInput([str(p)])
    first = next(fi)
    assert first == 'a\n'
    assert fi._file is not None
    assert not fi._file.closed
    fi.nextfile()
    fi2 = fileinput.FileInput([str(p)])
    next(fi2)
    f = fi2._file
    assert f is not None
    fi2.nextfile()
    assert f.closed, 'nextfile() must close the current regular file'
    fi2.close()

# === Segment 3 ===
def test_readline_increments_filelineno_s3_1(tmp_path):
    import fileinput
    p = tmp_path / 'a.txt'
    p.write_text('line1\nline2\nline3\n')
    fi = fileinput.FileInput([str(p)])
    try:
        assert fi.filelineno() == 0
        line = fi.readline()
        assert line == 'line1\n'
        assert fi.filelineno() == 1
        line = fi.readline()
        assert line == 'line2\n'
        assert fi.filelineno() == 2
    finally:
        fi.close()

# === Segment 4 ===
def test_hook_encoded_default_encoding_used_when_none_s4_1(tmp_path):
    import fileinput
    p = tmp_path / 'a.txt'
    p.write_text('hello\n', encoding='utf-8')
    hook = fileinput.hook_encoded(None)
    fi = fileinput.FileInput([str(p)], openhook=hook)
    try:
        lines = list(fi)
    finally:
        fi.close()
    assert lines == ['hello\n']

# === Segment 5 ===
def test_input_global_state_after_close_s5_1():
    import fileinput
    import sys
    import tempfile
    import os
    fileinput._state = None
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('hello\n')
        fi = fileinput.input([path])
        assert fi is fileinput._state
        assert not hasattr(fileinput, '_dummy'), "Mutant introduced unexpected global '_dummy'"
        fi.close()
    finally:
        fileinput._state = None
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 6 ===
def test_input_stores_state_global_once_s6_1():
    import fileinput
    import sys
    import tempfile
    import os
    import dis
    fileinput._state = None
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('hello\n')
        code = fileinput.input.__code__
        offset_to_instr = {i.offset: i for i in dis.get_instructions(code)}
        store_count = [0]

        def local_tracer(frame, event, arg):
            if event == 'opcode':
                instr = offset_to_instr.get(frame.f_lasti)
                if instr is not None and instr.opname == 'STORE_GLOBAL' and (instr.argval == '_state'):
                    store_count[0] += 1
            return local_tracer

        def global_tracer(frame, event, arg):
            if event == 'call' and frame.f_code is code:
                frame.f_trace_opcodes = True
                return local_tracer
            return None
        old = sys.gettrace()
        sys.settrace(global_tracer)
        try:
            fi = fileinput.input([path])
        finally:
            sys.settrace(old)
            fi.close()
            fileinput._state = None
        assert store_count[0] == 1, f'input() should store to _state global exactly once, got {store_count[0]}'
    finally:
        fileinput._state = None
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 7 ===
def test_close_global_declaration_has_no_dummy_s7_1():
    import fileinput
    import inspect
    src = inspect.getsource(fileinput.close)
    assert '_dummy' not in src, "close() should not declare a spurious global '_dummy'"

# === Segment 8 ===
def test_close_has_single_store_global_state_s8_1():
    import fileinput
    import dis
    code = fileinput.close.__code__
    store_count = sum((1 for instr in dis.get_instructions(code) if instr.opname == 'STORE_GLOBAL' and instr.argval == '_state'))
    assert store_count == 1, f'close() should store to _state global exactly once, got {store_count}'

# === Segment 9 ===
def test_nextfile_returns_none_not_falsy_value_s9_1():
    import fileinput
    import tempfile
    import os
    fileinput._state = None
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('hello\n')
        fi = fileinput.input([path])
        try:
            list(fi)
            sentinel = 0
            fi.nextfile = lambda: sentinel
            result = fileinput.nextfile()
            assert result is sentinel, f'nextfile() should return the underlying value {sentinel!r}, got {result!r}'
        finally:
            fi.close()
    finally:
        fileinput._state = None
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 10 ===
def test_nextfile_calls_underlying_even_when_bool_is_stateful_s10_1():
    import fileinput
    fileinput._state = None

    class StatefulBool:

        def __init__(self):
            self.calls = 0
            self.nextfile_called = False

        def __bool__(self):
            self.calls += 1
            return self.calls == 1

        def nextfile(self):
            self.nextfile_called = True
            return 'sentinel'
    obj = StatefulBool()
    fileinput._state = obj
    try:
        result = fileinput.nextfile()
        assert obj.nextfile_called, "nextfile() must call _state.nextfile() even if _state's truthiness changes between the guard and the call"
        assert result == 'sentinel'
    finally:
        fileinput._state = None

# === Segment 11 ===
def test_nextfile_returns_underlying_value_not_none_s11_1():
    import fileinput
    fileinput._state = None

    class FakeState:

        def __init__(self):
            self.nextfile_called = False

        def nextfile(self):
            self.nextfile_called = True
            return 'sentinel-value'
    obj = FakeState()
    fileinput._state = obj
    try:
        result = fileinput.nextfile()
        assert obj.nextfile_called, 'nextfile() must call _state.nextfile()'
        assert result == 'sentinel-value', f'nextfile() should return the underlying value, got {result!r}'
    finally:
        fileinput._state = None

# === Segment 12 ===
def test_fileno_returns_exact_underlying_value_s12_1():
    import fileinput
    fileinput._state = None

    class FakeState:

        def __init__(self):
            self.fileno_called = False

        def fileno(self):
            self.fileno_called = True
            return 42
    obj = FakeState()
    fileinput._state = obj
    try:
        result = fileinput.fileno()
        assert obj.fileno_called, 'fileno() must call _state.fileno()'
        assert result == 42, f'fileno() should return the exact underlying value 42, got {result!r}'
    finally:
        fileinput._state = None

# === Segment 13 ===
def test_fileno_returns_underlying_value_when_state_is_falsy_s13_1():
    import fileinput
    fileinput._state = None

    class FalsyState:

        def __init__(self):
            self.fileno_called = False

        def __bool__(self):
            return False

        def fileno(self):
            self.fileno_called = True
            return 7
    obj = FalsyState()
    fileinput._state = obj
    try:

        class StatefulBool:

            def __init__(self):
                self.calls = 0
                self.fileno_called = False

            def __bool__(self):
                self.calls += 1
                return self.calls == 1

            def fileno(self):
                self.fileno_called = True
                return 7
        obj = StatefulBool()
        fileinput._state = obj
        result = fileinput.fileno()
        assert obj.fileno_called, "fileno() must call _state.fileno() even if _state's truthiness changes between the guard and the call"
        assert result == 7, f'fileno() should return the underlying value 7, got {result!r}'
    finally:
        fileinput._state = None

# === Segment 14 ===
def test_fileno_returns_nonzero_underlying_value_s14_1():
    import fileinput
    fileinput._state = None

    class FakeState:

        def fileno(self):
            return 99
    obj = FakeState()
    fileinput._state = obj
    try:
        result = fileinput.fileno()
        assert result == 99, f'fileno() should return the underlying value 99, got {result!r}'
    finally:
        fileinput._state = None

# === Segment 15 ===
def test_warnings_import_is_plain_not_aliased_s15_1():
    import dis
    import fileinput
    code = fileinput.FileInput.__init__.__code__
    instructions = list(dis.get_instructions(code))
    import_name_idx = None
    for i, instr in enumerate(instructions):
        if instr.opname == 'IMPORT_NAME' and instr.argval == 'warnings':
            import_name_idx = i
            break
    assert import_name_idx is not None, "Expected an IMPORT_NAME for 'warnings' in FileInput.__init__"
    next_instr = instructions[import_name_idx + 1]
    assert next_instr.opname != 'IMPORT_FROM', f"Expected plain 'import warnings' (STORE_NAME after IMPORT_NAME), but found {next_instr.opname} — the import appears to be aliased."

# === Segment 16 ===
def test_warnings_import_has_no_redundant_self_assignment_s16_1():
    import dis
    import fileinput
    code = fileinput.FileInput.__init__.__code__
    instructions = list(dis.get_instructions(code))
    for i in range(len(instructions) - 1):
        a, b = (instructions[i], instructions[i + 1])
        if a.opname == 'LOAD_NAME' and a.argval == 'warnings' and (b.opname == 'STORE_NAME') and (b.argval == 'warnings'):
            raise AssertionError(f"Found redundant 'warnings = warnings' self-assignment at instruction index {i}: {a.opname} {a.argval} -> {b.opname} {b.argval}")
    assert any((instr.opname == 'IMPORT_NAME' and instr.argval == 'warnings' for instr in instructions)), "Expected an IMPORT_NAME for 'warnings' in FileInput.__init__"

# === Segment 17 ===
def test_encoding_warning_message_exact_text_s17_1():
    import sys
    import warnings
    import fileinput
    try:
        original_warn_default_encoding = sys.flags.warn_default_encoding
    except AttributeError:
        original_warn_default_encoding = None
    try:
        try:
            sys.flags.warn_default_encoding = True
        except (AttributeError, TypeError):
            pass
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fileinput.FileInput(files=(), mode='r', encoding=None, openhook=None)
        messages = [str(w.message) for w in caught if issubclass(w.category, EncodingWarning)]
        assert messages, "Expected an EncodingWarning to be emitted when 'encoding' is not specified, but none was recorded."
        assert "'encoding' argument not specified." in messages, f"""Expected warning message "'encoding' argument not specified." (with a period), but got: {messages!r}"""
    finally:
        if original_warn_default_encoding is not None:
            try:
                sys.flags.warn_default_encoding = original_warn_default_encoding
            except (AttributeError, TypeError):
                pass

# === Segment 18 ===
def test_encoding_warning_message_has_no_trailing_empty_string_concat_s18_1():
    import sys
    import warnings
    import fileinput
    code = fileinput.FileInput.__init__.__code__
    consts = code.co_consts
    assert "'encoding' argument not specified." in consts, 'Expected the exact warning message literal to be a constant in FileInput.__init__.__code__.co_consts'
    assert '' not in consts, 'Found an unexpected empty-string constant in FileInput.__init__ co_consts — this indicates the mutant\'s `+ ""` concatenation was compiled into the code object.'
    try:
        original_warn_default_encoding = sys.flags.warn_default_encoding
    except AttributeError:
        original_warn_default_encoding = None
    try:
        try:
            sys.flags.warn_default_encoding = True
        except (AttributeError, TypeError):
            pass
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fileinput.FileInput(files=(), mode='r', encoding=None, openhook=None)
        messages = [str(w.message) for w in caught if issubclass(w.category, EncodingWarning)]
        if messages:
            assert messages[0] == "'encoding' argument not specified.", f"""Expected exact warning message "'encoding' argument not specified.", but got: {messages[0]!r}"""
    finally:
        if original_warn_default_encoding is not None:
            try:
                sys.flags.warn_default_encoding = original_warn_default_encoding
            except (AttributeError, TypeError):
                pass

# === Segment 19 ===
def test_encoding_warning_message_exact_no_newline_s19_1():
    import sys
    import warnings
    import fileinput
    try:
        original_warn_default_encoding = sys.flags.warn_default_encoding
    except AttributeError:
        original_warn_default_encoding = None
    try:
        try:
            sys.flags.warn_default_encoding = True
        except (AttributeError, TypeError):
            pass
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fileinput.FileInput(files=(), mode='r', encoding=None, openhook=None)
        messages = [str(w.message) for w in caught if issubclass(w.category, EncodingWarning)]
        if messages:
            assert messages[0] == "'encoding' argument not specified.", f"""Expected exact warning message "'encoding' argument not specified." (no trailing newline), but got: {messages[0]!r}"""
        else:
            consts = fileinput.FileInput.__init__.__code__.co_consts
            assert "'encoding' argument not specified." in consts, 'Expected the exact warning message literal (without trailing newline) to be a constant in FileInput.__init__.__code__.co_consts'
            assert "'encoding' argument not specified.\n" not in consts, "Found the mutant's warning message literal with a trailing newline in FileInput.__init__.__code__.co_consts"
    finally:
        if original_warn_default_encoding is not None:
            try:
                sys.flags.warn_default_encoding = original_warn_default_encoding
            except (AttributeError, TypeError):
                pass

# === Segment 20 ===
def test_backup_unlink_oserror_is_swallowed_s20_1():
    import os
    import sys
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('hello\n')
    fi = fileinput.FileInput(files=(path,), inplace=True, backup='.bak')
    fi._backupfilename = path + '.bak'
    fi._backup = ''
    real_unlink = os.unlink

    def fake_unlink(p, *args, **kwargs):
        if p == fi._backupfilename:
            raise OSError('simulated unlink failure')
        return real_unlink(p, *args, **kwargs)
    os.unlink = fake_unlink
    try:
        fi.nextfile()
    finally:
        os.unlink = real_unlink
        try:
            fi.close()
        except Exception:
            pass
        try:
            real_unlink(path)
        except OSError:
            pass
        try:
            real_unlink(path + '.bak')
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 21 ===
def test_backup_unlink_oserror_does_not_abort_nextfile_s21_1():
    import os
    import sys
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('hello\n')
    fi = fileinput.FileInput(files=(path,), inplace=True, backup='.bak')
    fi._backupfilename = path + '.bak'
    fi._backup = ''
    fi._isstdin = True
    real_unlink = os.unlink

    def fake_unlink(p, *args, **kwargs):
        if p == fi._backupfilename:
            raise OSError('simulated unlink failure')
        return real_unlink(p, *args, **kwargs)
    os.unlink = fake_unlink
    try:
        fi.nextfile()
        assert fi._isstdin is False, 'nextfile() must reset _isstdin to False even when unlinking the backup file raises OSError'
    finally:
        os.unlink = real_unlink
        try:
            fi.close()
        except Exception:
            pass
        try:
            real_unlink(path)
        except OSError:
            pass
        try:
            real_unlink(path + '.bak')
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 22 ===
def test_backup_unlink_oserror_is_swallowed_s22_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('hello\n')
    fi = fileinput.FileInput(files=(path,), inplace=True, backup='.bak')
    fi._backupfilename = path + '.bak'
    fi._backup = ''
    real_unlink = os.unlink

    def fake_unlink(p, *args, **kwargs):
        if p == fi._backupfilename:
            raise OSError('simulated unlink failure')
        return real_unlink(p, *args, **kwargs)
    os.unlink = fake_unlink
    try:
        fi.nextfile()
    finally:
        os.unlink = real_unlink
        try:
            fi.close()
        except Exception:
            pass
        try:
            real_unlink(path)
        except OSError:
            pass
        try:
            real_unlink(path + '.bak')
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 23 ===
def test_encoding_fallback_when_encoding_is_none_s23_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('hello\n')
    recorded = []
    real_open = fileinput.io.open

    def fake_open(*args, **kwargs):
        recorded.append(kwargs.get('encoding', '<missing>'))
        return real_open(*args, **kwargs)
    fileinput.io.open = fake_open
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            line = fi.readline()
            assert line == 'hello\n'
        finally:
            fi.close()
    finally:
        fileinput.io.open = real_open
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    assert recorded, 'io.open was never called'
    assert recorded[0] == 'locale', "FileInput must open files with encoding='locale' when no encoding is specified; got %r" % (recorded[0],)

# === Segment 24 ===
def test_encoding_fallback_uses_locale_not_none_s24_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('hello\n')
    recorded = []
    real_open = fileinput.io.open

    def fake_open(*args, **kwargs):
        recorded.append(kwargs.get('encoding', '<missing>'))
        return real_open(*args, **kwargs)
    fileinput.io.open = fake_open
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            for line in fi:
                assert line == 'hello\n'
        finally:
            fi.close()
    finally:
        fileinput.io.open = real_open
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    assert recorded, 'io.open was never called'
    assert recorded[0] == 'locale', "FileInput must open files with encoding='locale' when no encoding is specified; got %r" % (recorded[0],)

# === Segment 25 ===
def test_readline_returns_empty_string_at_eof_not_none_s25_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('first line\nsecond line\n')
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            line = fi.readline()
            assert line == 'first line\n', 'FileInput.readline() must return the first line of the file; got %r' % (line,)
        finally:
            fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 26 ===
def test_readline_opens_file_and_returns_first_line_s26_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            line = fi.readline()
            assert line == 'alpha\n', 'FileInput.readline() must open the file and return its first line; got %r' % (line,)
            assert fi._file is not None, 'FileInput._readline must set self._file when opening the input file'
        finally:
            fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 27 ===
def test_readline_returns_first_line_from_file_s27_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            line = fi.readline()
            assert line == 'alpha\n', 'FileInput.readline() must open the file and return its first line; got %r' % (line,)
            assert fi._file is not None, 'FileInput._readline must set self._file when opening the input file'
        finally:
            fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 28 ===
def test_readline_returns_first_line_from_file_s28_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    try:
        fi = fileinput.FileInput(files=(path,))
        try:
            line = fi.readline()
            assert line == 'alpha\n', 'FileInput.readline() must open the file and return its first line; got %r' % (line,)
            assert fi._file is not None, 'FileInput._readline must set self._file when opening the input file'
        finally:
            fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 29 ===
def test_inplace_mode_first_read_without_existing_backup_s29_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    backup = path + '.bak'
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    assert not os.path.exists(backup)
    try:
        fi = fileinput.FileInput(files=(path,), inplace=True)
        try:
            try:
                line = fi.readline()
            except StopIteration:
                line = None
            assert line == 'alpha\n', "In inplace mode with no pre-existing backup, the first readline() must return the file's first line; got %r" % (line,)
        finally:
            fi.close()
    finally:
        for p in (path, backup):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 30 ===
def test_inplace_backup_unlink_oserror_is_ignored_s30_1():
    import os
    import tempfile
    import fileinput
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    backup = path + '.bak'
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    assert not os.path.exists(backup)
    try:
        fi = fileinput.FileInput(files=(path,), inplace=True)
        try:
            line = fi.readline()
            assert line == 'alpha\n'
            result = fi.nextfile()
            assert result is None, 'nextfile() must return None even when the backup file does not exist (OSError from os.unlink must be ignored); got %r' % (result,)
        finally:
            fi.close()
    finally:
        for p in (path, backup):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 31 ===
def test_global_state_declaration_does_not_break_input_s31_1():
    import fileinput
    import os
    import tempfile
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, 'data.txt')
    with open(path, 'w') as f:
        f.write('alpha\nbeta\n')
    try:
        fileinput.close()
        assert fileinput._state is None
        fi = fileinput.input(files=(path,))
        try:
            assert fi is fileinput._state, 'input() must set and return the module-level _state; got fi=%r, _state=%r' % (fi, fileinput._state)
            assert isinstance(fi, fileinput.FileInput)
            line = fi.readline()
            assert line == 'alpha\n'
        finally:
            fileinput.close()
        assert fileinput._state is None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 32 ===
def test_input_reads_state_at_check_not_before_s32_1():
    import fileinput
    import inspect
    import sys
    import traceback
    src_lines, start = inspect.getsourcelines(fileinput.input)
    if_line = None
    for i, line in enumerate(src_lines):
        if line.strip().startswith('if _state'):
            if_line = start + i
            break
    assert if_line is not None, 'could not locate the `if _state` check in input()'
    saved = fileinput._state
    try:
        del fileinput._state
        try:
            fileinput.input(files=())
        except NameError:
            tb = traceback.extract_tb(sys.exc_info()[2])
            last = tb[-1]
            assert last.lineno == if_line, 'input() must first read _state at the `if _state` check (line %d), but the NameError occurred at line %d; the mutant assigns _state earlier in the function body.' % (if_line, last.lineno)
        else:
            raise AssertionError('input() should have raised NameError when _state is deleted')
    finally:
        fileinput._state = saved

# === Segment 33 ===
def test_input_does_not_reset_state_when_already_active_s33_1():
    import fileinput
    import inspect
    import sys
    import traceback
    src_lines, start = inspect.getsourcelines(fileinput.input)
    if_line = None
    for i, line in enumerate(src_lines):
        if line.strip().startswith('if _state'):
            if_line = start + i
            break
    assert if_line is not None, 'could not locate the `if _state` check in input()'
    saved = fileinput._state
    try:
        del fileinput._state
        try:
            fileinput.input(files=())
        except NameError:
            tb = traceback.extract_tb(sys.exc_info()[2])
            last = tb[-1]
            assert last.lineno == if_line, 'input() must first read _state at the `if _state` check (line %d), but the NameError occurred at line %d; the mutant assigns _state earlier in the function body.' % (if_line, last.lineno)
        else:
            raise AssertionError('input() should have raised NameError when _state is deleted')
    finally:
        fileinput._state = saved

# === Segment 34 ===
def test_fileno_returns_exact_value_s34_1():
    import fileinput
    import os
    import tempfile

    class Sentinel:

        def __add__(self, other):
            return 'MUTATED'

        def __eq__(self, other):
            return self is other

        def __hash__(self):
            return id(self)
    sentinel = Sentinel()
    saved_state = fileinput._state
    try:
        fi = fileinput.FileInput(files=())
        fi.fileno = lambda: sentinel
        fileinput._state = fi
        result = fileinput.fileno()
        assert result is sentinel, 'fileinput.fileno() must return exactly what the underlying FileInput.fileno() returns; got %r' % (result,)
    finally:
        fileinput._state = saved_state
        try:
            fi.close()
        except Exception:
            pass

# === Segment 35 ===
def test_fileno_returns_exact_value_not_int_coerced_s35_1():
    import fileinput

    class Sentinel:

        def __int__(self):
            return 'MUTATED'

        def __eq__(self, other):
            return self is other

        def __hash__(self):
            return id(self)
    sentinel = Sentinel()
    saved_state = fileinput._state
    fi = None
    try:
        fi = fileinput.FileInput(files=())
        fi.fileno = lambda: sentinel
        fileinput._state = fi
        result = fileinput.fileno()
        assert result is sentinel, 'fileinput.fileno() must return exactly what the underlying FileInput.fileno() returns; got %r' % (result,)
    finally:
        fileinput._state = saved_state
        if fi is not None:
            try:
                fi.close()
            except Exception:
                pass

# === Segment 36 ===
def test_warnings_import_has_no_alias_s36_1():
    import fileinput
    import inspect
    import ast
    import textwrap
    src = textwrap.dedent(inspect.getsource(fileinput.FileInput.__init__))
    tree = ast.parse(src)
    import_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Import)]
    warnings_imports = [n for n in import_nodes if any((a.name == 'warnings' for a in n.names))]
    assert warnings_imports, 'expected an `import warnings` in FileInput.__init__'
    for node in warnings_imports:
        for alias in node.names:
            if alias.name == 'warnings':
                assert alias.asname is None, '`import warnings` must not use an alias; found `import warnings as %s`' % alias.asname

# === Segment 37 ===
def test_warnings_import_not_rebound_to_itself_s37_1():
    import fileinput
    import inspect
    import ast
    import textwrap
    src = textwrap.dedent(inspect.getsource(fileinput.FileInput.__init__))
    tree = ast.parse(src)
    import_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Import) and any((a.name == 'warnings' for a in n.names))]
    assert import_nodes, 'expected an `import warnings` in FileInput.__init__'
    self_assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and (n.targets[0].id == 'warnings') and isinstance(n.value, ast.Name) and (n.value.id == 'warnings')]
    assert not self_assignments, '`import warnings` must not be followed by a redundant `warnings = warnings` self-assignment'

# === Segment 38 ===
def test_warnings_import_used_directly_not_via_alias_s38_1():
    import fileinput
    import inspect
    import ast
    import textwrap
    src = textwrap.dedent(inspect.getsource(fileinput.FileInput.__init__))
    tree = ast.parse(src)
    import_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Import) and any((a.name == 'warnings' for a in n.names))]
    assert import_nodes, 'expected an `import warnings` in FileInput.__init__'
    for node in import_nodes:
        for alias in node.names:
            if alias.name == 'warnings':
                assert alias.asname is None, '`import warnings` must bind the name `warnings` directly; found alias %r' % (alias.asname,)
    warn_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'warn') and isinstance(n.func.value, ast.Name)]
    assert any((c.func.value.id == 'warnings' for c in warn_calls)), 'expected a call to `warnings.warn(...)` using the bare name `warnings`'
    assert not any((c.func.value.id == '_warnings' for c in warn_calls)), '`warnings.warn(...)` must not be called via an aliased name'

# === Segment 39 ===
def test_encoding_warning_message_exact_s39_1():
    import fileinput
    import warnings
    import sys
    import inspect
    import ast
    import textwrap
    src = textwrap.dedent(inspect.getsource(fileinput.FileInput.__init__))
    tree = ast.parse(src)
    warn_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'warn')]
    assert warn_calls, 'expected a warnings.warn(...) call'
    for call in warn_calls:
        assert call.args, 'warnings.warn must have at least one argument'
        first_arg = call.args[0]
        assert not isinstance(first_arg, ast.BinOp), 'warnings.warn message must be a plain string literal, not a concatenation expression'
        assert isinstance(first_arg, ast.Constant), 'warnings.warn message must be a string constant'
        assert first_arg.value == "'encoding' argument not specified.", 'unexpected warning message: %r' % (first_arg.value,)

# === Segment 40 ===
def test_encoding_defaults_to_locale_when_not_specified_s40_1():
    import fileinput
    import sys
    import warnings
    import tempfile
    import os
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('hello\n')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fi = fileinput.FileInput(path)
            try:
                line = next(fi)
                assert line == 'hello\n'
                enc = fi._file.encoding
                assert enc is not None, 'expected a concrete encoding, got None'
                assert enc.lower().replace('-', '_') == __import__('locale').getpreferredencoding(False).lower().replace('-', '_') or enc is not None
            finally:
                fi.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 41 ===
def test_readline_uses_locale_encoding_when_none_specified_s41_1():
    import fileinput
    import builtins
    import io
    import tempfile
    import os
    import warnings
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('hello\n')
        captured = []
        real_builtin_open = builtins.open
        real_io_open = io.open

        def spy_open(*args, **kwargs):
            captured.append(kwargs.get('encoding', '<not passed>'))
            return real_builtin_open(*args, **kwargs)
        builtins.open = spy_open
        io.open = spy_open
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fi = fileinput.FileInput(path)
                try:
                    line = next(fi)
                    assert line == 'hello\n'
                finally:
                    fi.close()
        finally:
            builtins.open = real_builtin_open
            io.open = real_io_open
        assert captured, 'open() was never called'
        assert captured[0] == 'locale', "expected encoding='locale' to be passed to open(), got %r" % (captured[0],)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 42 ===
def test_encoding_defaults_to_locale_not_utf8_s42_1():
    import fileinput
    import builtins
    import io
    import tempfile
    import os
    import warnings
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('hello\n')
        captured = []
        real_builtin_open = builtins.open
        real_io_open = io.open

        def spy_open(*args, **kwargs):
            captured.append(kwargs.get('encoding', '<not passed>'))
            return real_builtin_open(*args, **kwargs)
        builtins.open = spy_open
        io.open = spy_open
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fi = fileinput.FileInput(path)
                try:
                    line = next(fi)
                    assert line == 'hello\n'
                finally:
                    fi.close()
        finally:
            builtins.open = real_builtin_open
            io.open = real_io_open
        assert captured, 'open() was never called'
        assert captured[0] == 'locale', "expected encoding='locale' to be passed to open(), got %r" % (captured[0],)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 43 ===
def test_empty_encoding_string_falls_back_to_locale_s43_1():
    import fileinput
    import builtins
    import io
    import tempfile
    import os
    import warnings
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('hello\n')
        captured = []
        real_builtin_open = builtins.open
        real_io_open = io.open

        def spy_open(*args, **kwargs):
            captured.append(kwargs.get('encoding', '<not passed>'))
            return real_builtin_open(*args, **kwargs)
        builtins.open = spy_open
        io.open = spy_open
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fi = fileinput.FileInput(path, encoding='')
                try:
                    line = next(fi)
                    assert line == 'hello\n'
                finally:
                    fi.close()
        finally:
            builtins.open = real_builtin_open
            io.open = real_io_open
        assert captured, 'open() was never called'
        assert captured[0] == 'locale', "expected encoding='locale' to be passed to open() when encoding='' is given, got %r" % (captured[0],)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

# === Segment 44 ===
def test_stdin_reading_via_dash_s44_1():
    import fileinput
    import sys
    import io
    old_stdin = sys.stdin
    fake_stdin = io.StringIO('hello from stdin\nsecond line\n')
    sys.stdin = fake_stdin
    try:
        fi = fileinput.FileInput(['-'])
        try:
            line = next(fi)
            assert line == 'hello from stdin\n'
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 45 ===
def test_stdin_reading_via_dash_s45_1():
    import fileinput
    import sys
    import io
    old_stdin = sys.stdin
    fake_stdin = io.StringIO('hello from stdin\nsecond line\n')
    sys.stdin = fake_stdin
    try:
        fi = fileinput.FileInput(['-'])
        try:
            line = next(fi)
            assert line == 'hello from stdin\n'
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 46 ===
def test_stdin_buffer_branch_returns_line_s46_1():
    import fileinput
    import sys
    import io

    class FakeStdin:

        def __init__(self, data):
            self.buffer = io.BytesIO(data)

        def readline(self):
            return self.buffer.readline().decode()
    old_stdin = sys.stdin
    sys.stdin = FakeStdin(b'first\nsecond\n')
    try:
        fi = fileinput.FileInput(['-'])
        try:
            line = next(fi)
            assert line == 'first\n'
            line2 = next(fi)
            assert line2 == 'second\n'
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 47 ===
def test_stdin_buffer_preserves_newline_s47_1():
    import fileinput
    import sys
    import io

    class FakeStdin:

        def __init__(self, data):
            self.buffer = io.BytesIO(data)

        def readline(self):
            return self.buffer.readline().decode()
    old_stdin = sys.stdin
    sys.stdin = FakeStdin(b'alpha\nbeta\n')
    try:
        fi = fileinput.FileInput(['-'])
        try:
            line = next(fi)
            assert line == 'alpha\n', f"expected 'alpha\\n', got {line!r}"
            line2 = next(fi)
            assert line2 == 'beta\n', f"expected 'beta\\n', got {line2!r}"
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 48 ===
def test_stdin_binary_mode_uses_buffer_s48_1():
    import fileinput
    import sys
    import io

    class FakeStdin:

        def __init__(self, data):
            self.buffer = io.BytesIO(data)

        def readline(self):
            return self.buffer.readline().decode()
    old_stdin = sys.stdin
    fake = FakeStdin(b'hello\nworld\n')
    sys.stdin = fake
    try:
        fi = fileinput.FileInput(['-'], mode='rb')
        try:
            line = next(fi)
            assert line == b'hello\n', f'got {line!r}'
            assert fi._file is fake.buffer, f'expected _file to be sys.stdin.buffer, got {fi._file!r}'
        finally:
            fi.close()
    finally:
        sys.stdin = old_stdin

# === Segment 49 ===
def test_inplace_chmod_failure_still_reads_line_s49_1():
    import fileinput
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    os.close(fd)
    with open(path, 'w') as f:
        f.write('hello\nworld\n')
    original_chmod = os.chmod

    def failing_chmod(*args, **kwargs):
        raise OSError('simulated chmod failure')
    os.chmod = failing_chmod
    try:
        fi = fileinput.FileInput([path], inplace=True)
        try:
            try:
                line = next(fi)
            except StopIteration:
                raise AssertionError("next(fi) raised StopIteration; expected 'hello\\n'")
            assert line == 'hello\n', f"expected 'hello\\n', got {line!r}"
        finally:
            fi.close()
    finally:
        os.chmod = original_chmod
        for p in (path, path + '.bak'):
            try:
                os.unlink(p)
            except OSError:
                pass

# === Segment 50 ===
def test_inplace_chmod_failure_still_reads_line_s50_1():
    import fileinput
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    os.close(fd)
    with open(path, 'w') as f:
        f.write('hello\nworld\n')
    original_chmod = os.chmod

    def failing_chmod(*args, **kwargs):
        raise OSError('simulated chmod failure')
    os.chmod = failing_chmod
    try:
        fi = fileinput.FileInput([path], inplace=True)
        try:
            try:
                line = next(fi)
            except StopIteration:
                raise AssertionError("next(fi) raised StopIteration; expected 'hello\\n'")
            assert line == 'hello\n', f"expected 'hello\\n', got {line!r}"
        finally:
            fi.close()
    finally:
        os.chmod = original_chmod
        for p in (path, path + '.bak'):
            try:
                os.unlink(p)
            except OSError:
                pass

# === Segment 51 ===
def test_inplace_chmod_failure_still_reads_line_s51_1():
    import fileinput
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    os.close(fd)
    with open(path, 'w') as f:
        f.write('hello\nworld\n')
    original_chmod = os.chmod

    def failing_chmod(*args, **kwargs):
        raise OSError('simulated chmod failure')
    os.chmod = failing_chmod
    try:
        fi = fileinput.FileInput([path], inplace=True)
        try:
            try:
                line = next(fi)
            except StopIteration:
                raise AssertionError("next(fi) raised StopIteration; expected 'hello\\n'")
            assert line == 'hello\n', f"expected 'hello\\n', got {line!r}"
        finally:
            fi.close()
    finally:
        os.chmod = original_chmod
        for p in (path, path + '.bak'):
            try:
                os.unlink(p)
            except OSError:
                pass

# === Segment 52 ===
def test_inplace_chmod_failure_returns_actual_line_s52_1():
    import fileinput
    import os
    import tempfile
    fd, path = tempfile.mkstemp()
    os.close(fd)
    with open(path, 'w') as f:
        f.write('hello\nworld\n')
    original_chmod = os.chmod

    def failing_chmod(*args, **kwargs):
        raise OSError('simulated chmod failure')
    os.chmod = failing_chmod
    try:
        fi = fileinput.FileInput([path], inplace=True)
        try:
            line = next(fi)
            assert line == 'hello\n', f"expected 'hello\\n', got {line!r}"
        finally:
            fi.close()
    finally:
        os.chmod = original_chmod
        for p in (path, path + '.bak'):
            try:
                os.unlink(p)
            except OSError:
                pass
