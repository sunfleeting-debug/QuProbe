# === Segment 0 ===
import bz2
import gzip
import io
import os
import sys
import warnings
from types import GenericAlias
import pytest
import fileinput
from fileinput import FileInput, close, filename, fileno, filelineno, hook_compressed, hook_encoded, input, isfirstline, isstdin, lineno, nextfile

@pytest.fixture(autouse=True)
def _clean_state():
    """Ensure the module-level _state is reset before and after each test."""
    fileinput.close()
    yield
    fileinput.close()

@pytest.fixture
def tmp_text(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('line1\nline2\nline3\n')
    return str(p)

@pytest.fixture
def tmp_text2(tmp_path):
    p = tmp_path / 'b.txt'
    p.write_text('b1\nb2\n')
    return str(p)

class _FakeFlags:
    """Stand-in for sys.flags allowing mutable warn_default_encoding."""

    def __init__(self, warn_default_encoding=0):
        self.warn_default_encoding = warn_default_encoding

@pytest.fixture
def fake_flags(monkeypatch):
    """Replace sys.flags with a mutable stand-in so warn_default_encoding can be toggled."""
    flags = _FakeFlags()
    monkeypatch.setattr(fileinput.sys, 'flags', flags, raising=False)
    return flags

def test_no_active_input_raises_s0_1():
    for fn in (nextfile, filename, lineno, filelineno, fileno, isfirstline, isstdin):
        with pytest.raises(RuntimeError, match='no active input'):
            fn()

def test_close_idempotent_s0_2():
    close()
    close()
    assert fileinput._state is None

def test_input_already_active_s0_3(tmp_text):
    fi = input(tmp_text)
    assert fileinput._state is fi
    fi2 = input(tmp_text)
    assert fi2 is not fi
    next(fi2)
    with pytest.raises(RuntimeError, match='input\\(\\) already active'):
        input(tmp_text)

def test_input_already_active_after_read_s0_4(tmp_text):
    fi = input(tmp_text)
    next(fi)
    with pytest.raises(RuntimeError, match='input\\(\\) already active'):
        input(tmp_text)

def test_module_level_accessors_s0_5(tmp_text):
    fi = input(tmp_text)
    line = next(fi)
    assert line == 'line1\n'
    assert filename() == tmp_text
    assert lineno() == 1
    assert filelineno() == 1
    assert isfirstline() is True
    assert isstdin() is False
    assert fileno() >= 0

def test_module_level_nextfile_s0_6(tmp_text, tmp_text2):
    fi = input([tmp_text, tmp_text2])
    next(fi)
    assert fi.filename() == tmp_text
    nextfile()
    next(fi)
    assert fi.filename() == tmp_text2

def test_files_str_s0_7(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._files == (tmp_text,)

def test_files_pathlike_s0_8(tmp_path):
    p = tmp_path / 'x.txt'
    p.write_text('hi\n')
    fi = FileInput(p)
    assert fi._files == (str(p),)

def test_files_none_uses_argv_s0_9(monkeypatch, tmp_text):
    monkeypatch.setattr(sys, 'argv', ['prog', tmp_text])
    fi = FileInput(None)
    assert fi._files == (tmp_text,)

def test_files_empty_iterable_s0_10(tmp_text):
    fi = FileInput([])
    assert fi._files == ('-',)

def test_files_none_empty_argv_s0_11(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])
    fi = FileInput(None)
    assert fi._files == ('-',)

def test_files_tuple_s0_12(tmp_text, tmp_text2):
    fi = FileInput((tmp_text, tmp_text2))
    assert fi._files == (tmp_text, tmp_text2)

def test_files_generator_s0_13(tmp_text, tmp_text2):
    fi = FileInput((f for f in (tmp_text, tmp_text2)))
    assert fi._files == (tmp_text, tmp_text2)

def test_mode_invalid_s0_14():
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput(None, mode='w')
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput(None, mode='rw')

def test_mode_rb_s0_15():
    fi = FileInput(None, mode='rb')
    assert fi._mode == 'rb'
    assert fi._write_mode == 'wb'

def test_mode_r_write_mode_s0_16():
    fi = FileInput(None, mode='r')
    assert fi._mode == 'r'
    assert fi._write_mode == 'w'

def test_openhook_inplace_raises_s0_17(tmp_text):
    with pytest.raises(ValueError, match='cannot use an opening hook in inplace mode'):
        FileInput(tmp_text, inplace=True, openhook=lambda f, m: open(f, m))

def test_openhook_not_callable_s0_18(tmp_text):
    with pytest.raises(ValueError, match='openhook must be callable'):
        FileInput(tmp_text, openhook=42)

def test_openhook_callable_ok_s0_19(tmp_text):
    calls = []

    def hook(f, m):
        calls.append((f, m))
        return open(f, m)
    fi = FileInput(tmp_text, openhook=hook)
    next(fi)
    assert calls == [(tmp_text, 'r')]

def test_openhook_with_encoding_s0_20(tmp_text):
    calls = []

    def hook(f, m, encoding=None, errors=None):
        calls.append((f, m, encoding, errors))
        return open(f, m, encoding=encoding, errors=errors)
    fi = FileInput(tmp_text, openhook=hook, encoding='utf-8', errors='strict')
    next(fi)
    assert calls == [(tmp_text, 'r', 'utf-8', 'strict')]

def test_encoding_warning_s0_21(fake_flags):
    fake_flags.warn_default_encoding = 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput(None)
    assert any((issubclass(x.category, EncodingWarning) for x in w))

def test_encoding_warning_suppressed_with_encoding_s0_22(fake_flags):
    fake_flags.warn_default_encoding = 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput(None, encoding='utf-8')
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_encoding_warning_suppressed_binary_s0_23(fake_flags):
    fake_flags.warn_default_encoding = 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput(None, mode='rb')
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_encoding_warning_suppressed_openhook_s0_24(fake_flags):
    fake_flags.warn_default_encoding = 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        FileInput(None, openhook=lambda f, m: open(f, m))
    assert not any((issubclass(x.category, EncodingWarning) for x in w))

def test_iteration_multiple_files_s0_25(tmp_text, tmp_text2):
    fi = FileInput([tmp_text, tmp_text2])
    lines = list(fi)
    assert lines == ['line1\n', 'line2\n', 'line3\n', 'b1\n', 'b2\n']

def test_iter_returns_self_s0_26(tmp_text):
    fi = FileInput(tmp_text)
    assert iter(fi) is fi

def test_readline_returns_empty_at_eof_s0_27(tmp_text):
    fi = FileInput(tmp_text)
    while fi.readline():
        pass
    assert fi.readline() == ''

def test_readline_binary_eof_s0_28(tmp_path):
    p = tmp_path / 'bin.dat'
    p.write_bytes(b'ab\ncd\n')
    fi = FileInput(str(p), mode='rb')
    assert fi.readline() == b'ab\n'
    assert fi.readline() == b'cd\n'
    assert fi.readline() == b''

def test_next_stopiteration_s0_29(tmp_text):
    fi = FileInput(tmp_text)
    for _ in fi:
        pass
    with pytest.raises(StopIteration):
        next(fi)

def test_filename_after_nextfile_s0_30(tmp_text, tmp_text2):
    fi = FileInput([tmp_text, tmp_text2])
    next(fi)
    assert fi.filename() == tmp_text
    fi.nextfile()
    next(fi)
    assert fi.filename() == tmp_text2

def test_fileno_no_file_s0_31():
    fi = FileInput([])
    assert fi.fileno() == -1

def test_fileno_value_error_s0_32(tmp_text):
    fi = FileInput(tmp_text)
    next(fi)

    class FakeFile:

        def fileno(self):
            raise ValueError('no fileno')
    fi._file = FakeFile()
    assert fi.fileno() == -1

def test_stdin_dash_s0_33(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.StringIO('hello\nworld\n'))
    fi = FileInput(['-'])
    assert next(fi) == 'hello\n'
    assert fi.isstdin() is True
    assert fi.filename() == '<stdin>'

def test_stdin_dash_binary_s0_34(monkeypatch):
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'bin\n')))
    fi = FileInput(['-'], mode='rb')
    assert next(fi) == b'bin\n'
    assert fi.isstdin() is True

def test_isstdin_false_for_file_s0_35(tmp_text):
    fi = FileInput(tmp_text)
    next(fi)
    assert fi.isstdin() is False

def test_stdin_not_closed_nextfile_s0_36(monkeypatch):
    s = io.StringIO('x\n')
    monkeypatch.setattr(sys, 'stdin', s)
    fi = FileInput(['-'])
    next(fi)
    fi.nextfile()
    assert not s.closed

def test_context_manager_s0_37(tmp_text):
    with FileInput(tmp_text) as fi:
        assert next(fi) == 'line1\n'
    assert fi._files == ()
    assert fi._file is None

def test_close_sets_files_empty_s0_38(tmp_text):
    fi = FileInput(tmp_text)
    fi.close()
    assert fi._files == ()

def test_close_idempotent_instance_s0_39(tmp_text):
    fi = FileInput(tmp_text)
    fi.close()
    fi.close()
    assert fi._files == ()

def test_del_closes_s0_40(tmp_text):
    fi = FileInput(tmp_text)
    next(fi)
    fi.__del__()
    assert fi._files == ()

def test_inplace_backup_name_s0_41(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    fi = FileInput(str(p), inplace=True, backup='.orig')
    for line in fi:
        sys.stdout.write(line)
    fi.close()
    assert (tmp_path / 'in.txt.orig').exists()

def test_inplace_restores_stdout_s0_42(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    orig = sys.stdout
    with FileInput(str(p), inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    assert sys.stdout is orig

def test_inplace_backup_unlink_when_backup_falsy_s0_43(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    fi = FileInput(str(p), inplace=True, backup='.bak')
    next(fi)
    fi._backup = ''
    fi.nextfile()
    assert not (tmp_path / 'in.txt.bak').exists()

def test_hook_compressed_plain_s0_44(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('hello\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'hello\n'
    finally:
        f.close()

def test_hook_compressed_gz_s0_45(tmp_path):
    p = tmp_path / 'c.gz'
    with gzip.open(str(p), 'wt') as g:
        g.write('gzdata\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'gzdata\n'
    finally:
        f.close()

def test_hook_compressed_bz2_s0_46(tmp_path):
    p = tmp_path / 'c.bz2'
    with bz2.open(str(p), 'wt') as b:
        b.write('bzdata\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'bzdata\n'
    finally:
        f.close()

def test_hook_compressed_binary_gz_s0_47(tmp_path):
    p = tmp_path / 'c.gz'
    with gzip.open(str(p), 'wb') as g:
        g.write(b'raw\n')
    f = hook_compressed(str(p), 'rb')
    try:
        assert f.read() == b'raw\n'
    finally:
        f.close()

def test_hook_compressed_encoding_default_s0_48(tmp_path):
    p = tmp_path / 'c.gz'
    with gzip.open(str(p), 'wt', encoding='utf-8') as g:
        g.write('data\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'data\n'
    finally:
        f.close()

def test_hook_compressed_explicit_encoding_s0_49(tmp_path):
    p = tmp_path / 'c.gz'
    with gzip.open(str(p), 'wt', encoding='utf-8') as g:
        g.write('data\n')
    f = hook_compressed(str(p), 'r', encoding='utf-8', errors='strict')
    try:
        assert f.read() == 'data\n'
    finally:
        f.close()

def test_hook_compressed_plain_encoding_s0_50(tmp_path):
    p = tmp_path / 'plain.txt'
    p.write_text('hello\n', encoding='utf-8')
    f = hook_compressed(str(p), 'r', encoding='utf-8')
    try:
        assert f.read() == 'hello\n'
    finally:
        f.close()

def test_hook_encoded_s0_51(tmp_path):
    p = tmp_path / 'e.txt'
    p.write_text('café\n', encoding='utf-8')
    hook = hook_encoded('utf-8')
    f = hook(str(p), 'r')
    try:
        assert f.read() == 'café\n'
    finally:
        f.close()

def test_hook_encoded_errors_s0_52(tmp_path):
    p = tmp_path / 'e.txt'
    p.write_bytes(b'\xff\xfe\n')
    hook = hook_encoded('utf-8', errors='replace')
    f = hook(str(p), 'r')
    try:
        content = f.read()
    finally:
        f.close()
    assert '�' in content

def test_hook_encoded_used_with_fileinput_s0_53(tmp_path):
    p = tmp_path / 'e.txt'
    p.write_text('x\n', encoding='utf-8')
    fi = FileInput(str(p), openhook=hook_encoded('utf-8'))
    assert next(fi) == 'x\n'

def test_class_getitem_s0_54():
    alias = FileInput[str]
    assert isinstance(alias, GenericAlias)

def test_empty_file_s0_55(tmp_path):
    p = tmp_path / 'empty.txt'
    p.write_text('')
    fi = FileInput(str(p))
    assert list(fi) == []

def test_empty_file_readline_s0_56(tmp_path):
    p = tmp_path / 'empty.txt'
    p.write_text('')
    fi = FileInput(str(p))
    assert fi.readline() == ''

def test_multiple_empty_files_s0_57(tmp_path):
    p1 = tmp_path / 'e1.txt'
    p2 = tmp_path / 'e2.txt'
    p1.write_text('')
    p2.write_text('')
    fi = FileInput([str(p1), str(p2)])
    assert list(fi) == []

def test_nextfile_before_read_s0_58(tmp_text):
    fi = FileInput(tmp_text)
    fi.nextfile()
    assert fi._file is None

def test_nextfile_twice_s0_59(tmp_text):
    fi = FileInput(tmp_text)
    next(fi)
    fi.nextfile()
    fi.nextfile()
    assert fi._file is None

def test_filename_before_read_s0_60(tmp_text):
    fi = FileInput(tmp_text)
    assert fi.filename() is None

def test_lineno_before_read_s0_61(tmp_text):
    fi = FileInput(tmp_text)
    assert fi.lineno() == 0

def test_filelineno_before_read_s0_62(tmp_text):
    fi = FileInput(tmp_text)
    assert fi.filelineno() == 0

def test_isfirstline_before_read_s0_63(tmp_text):
    fi = FileInput(tmp_text)
    assert fi.isfirstline() is False

def test_isstdin_before_read_s0_64(tmp_text):
    fi = FileInput(tmp_text)
    assert fi.isstdin() is False

def test_readline_after_close_s0_65(tmp_text):
    fi = FileInput(tmp_text)
    fi.close()
    assert fi.readline() == ''

def test_iteration_after_close_s0_66(tmp_text):
    fi = FileInput(tmp_text)
    fi.close()
    assert list(fi) == []

def test_encoding_errors_passed_s0_67(tmp_path):
    p = tmp_path / 'e.txt'
    p.write_bytes(b'\xff\n')
    fi = FileInput(str(p), encoding='utf-8', errors='replace')
    line = next(fi)
    assert '�' in line

def test_binary_mode_read_s0_68(tmp_path):
    p = tmp_path / 'b.dat'
    p.write_bytes(b'\x00\x01\x02\n')
    fi = FileInput(str(p), mode='rb')
    assert next(fi) == b'\x00\x01\x02\n'

def test_openhook_binary_s0_69(tmp_path):
    p = tmp_path / 'b.dat'
    p.write_bytes(b'bin\n')
    fi = FileInput(str(p), mode='rb', openhook=lambda f, m: open(f, m))
    assert next(fi) == b'bin\n'

def test_close_restores_stdout_s0_70(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    orig = sys.stdout
    fi = FileInput(str(p), inplace=True)
    next(fi)
    assert sys.stdout is not orig
    fi.close()
    assert sys.stdout is orig

def test_nextfile_restores_stdout_s0_71(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    orig = sys.stdout
    fi = FileInput(str(p), inplace=True)
    next(fi)
    assert sys.stdout is not orig
    fi.nextfile()
    assert sys.stdout is orig

def test_backupfilename_reset_s0_72(tmp_text):
    fi = FileInput(tmp_text)
    next(fi)
    assert fi._backupfilename == 0

def test_openhook_lazy_s0_73(tmp_text):
    calls = []

    def hook(f, m):
        calls.append(1)
        return open(f, m)
    fi = FileInput(tmp_text, openhook=hook)
    assert calls == []
    next(fi)
    assert calls == [1]

def test_inplace_output_is_stdout_s0_74(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('a\n')
    fi = FileInput(str(p), inplace=True)
    next(fi)
    assert sys.stdout is fi._output
    fi.close()

def test_inplace_with_encoding_s0_75(tmp_path):
    p = tmp_path / 'in.txt'
    p.write_text('café\n', encoding='utf-8')
    fi = FileInput(str(p), inplace=True, encoding='utf-8')
    for line in fi:
        sys.stdout.write(line.upper())
    fi.close()
    assert p.read_text(encoding='utf-8') == 'CAFÉ\n'

def test_hook_compressed_unknown_ext_s0_76(tmp_path):
    p = tmp_path / 'file.xyz'
    p.write_text('data\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'data\n'
    finally:
        f.close()

def test_hook_compressed_no_ext_s0_77(tmp_path):
    p = tmp_path / 'noext'
    p.write_text('data\n')
    f = hook_compressed(str(p), 'r')
    try:
        assert f.read() == 'data\n'
    finally:
        f.close()

def test_hook_encoded_returns_callable_s0_78():
    hook = hook_encoded('utf-8')
    assert callable(hook)

def test_hook_encoded_errors_none_s0_79(tmp_path):
    p = tmp_path / 'e.txt'
    p.write_text('x\n', encoding='utf-8')
    hook = hook_encoded('utf-8', errors=None)
    f = hook(str(p), 'r')
    try:
        assert f.read() == 'x\n'
    finally:
        f.close()

def test_files_none_with_argv_files_s0_80(monkeypatch, tmp_text, tmp_text2):
    monkeypatch.setattr(sys, 'argv', ['prog', tmp_text, tmp_text2])
    fi = FileInput(None)
    assert fi._files == (tmp_text, tmp_text2)

def test_nextfile_no_file_s0_81(tmp_text):
    fi = FileInput(tmp_text)
    fi.nextfile()
    assert fi._file is None
    assert fi._savestdout is None
    assert fi._output is None

def test_readline_loop_multiple_files_s0_82(tmp_text, tmp_text2):
    fi = FileInput([tmp_text, tmp_text2])
    lines = []
    while True:
        line = fi.readline()
        if not line:
            break
        lines.append(line)
    assert lines == ['line1\n', 'line2\n', 'line3\n', 'b1\n', 'b2\n']

def test_iteration_skips_empty_files_s0_83(tmp_path):
    p1 = tmp_path / 'e1.txt'
    p2 = tmp_path / 'n.txt'
    p1.write_text('')
    p2.write_text('data\n')
    fi = FileInput([str(p1), str(p2)])
    assert list(fi) == ['data\n']

def test_filelineno_after_nextfile_s0_84(tmp_text, tmp_text2):
    fi = FileInput([tmp_text, tmp_text2])
    next(fi)
    next(fi)
    assert fi.filelineno() == 2
    fi.nextfile()
    next(fi)
    assert fi.filelineno() == 1

def test_encoding_attribute_s0_85(tmp_text):
    fi = FileInput(tmp_text, encoding='utf-8', errors='strict')
    assert fi._encoding == 'utf-8'
    assert fi._errors == 'strict'

def test_encoding_none_attribute_s0_86(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._encoding is None
    assert fi._errors is None

def test_inplace_attribute_s0_87(tmp_text):
    fi = FileInput(tmp_text, inplace=True)
    assert fi._inplace is True

def test_backup_attribute_s0_88(tmp_text):
    fi = FileInput(tmp_text, backup='.orig')
    assert fi._backup == '.orig'

def test_mode_attribute_default_s0_89(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._mode == 'r'
    assert fi._write_mode == 'w'

def test_openhook_attribute_s0_90(tmp_text):
    hook = lambda f, m: open(f, m)
    fi = FileInput(tmp_text, openhook=hook)
    assert fi._openhook is hook

def test_openhook_attribute_none_s0_91(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._openhook is None

def test_savestdout_initial_none_s0_92(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._savestdout is None

def test_output_initial_none_s0_93(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._output is None

def test_file_initial_none_s0_94(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._file is None

def test_isstdin_initial_false_s0_95(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._isstdin is False

def test_backupfilename_initial_none_s0_96(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._backupfilename is None

def test_startlineno_initial_zero_s0_97(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._startlineno == 0

def test_filelineno_initial_zero_s0_98(tmp_text):
    fi = FileInput(tmp_text)
    assert fi._filelineno == 0
