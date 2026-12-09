import io
import os
import sys
import gzip
import bz2
import pytest
import fileinput
from fileinput import (
    input, close, nextfile, filename, lineno, filelineno, fileno,
    isfirstline, isstdin, FileInput, hook_compressed, hook_encoded,
)


@pytest.fixture(autouse=True)
def _cleanup_state():
    try:
        fileinput.close()
    except Exception:
        pass
    yield
    try:
        fileinput.close()
    except Exception:
        pass


@pytest.fixture
def tmp_files(tmp_path):
    f1 = tmp_path / "a.txt"
    f1.write_text("line1\nline2\nline3\n", newline="")
    f2 = tmp_path / "b.txt"
    f2.write_text("alpha\nbeta\n", newline="")
    return [str(f1), str(f2)]


# ---------- module-level functions ----------

def test_input_returns_fileinput_instance(tmp_files):
    fi = input(tmp_files)
    assert isinstance(fi, FileInput)
    close()


def test_input_already_active_raises(tmp_files):
    fi = input(tmp_files)
    next(fi)
    with pytest.raises(RuntimeError, match="input\\(\\) already active"):
        input(tmp_files)
    close()


def test_close_without_active_is_noop():
    close()


def test_nextfile_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        nextfile()


def test_filename_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        filename()


def test_lineno_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        lineno()


def test_filelineno_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        filelineno()


def test_fileno_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        fileno()


def test_isfirstline_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        isfirstline()


def test_isstdin_without_active_raises():
    with pytest.raises(RuntimeError, match="no active input\\(\\)"):
        isstdin()


def test_module_level_functions_after_input(tmp_files):
    fi = input(tmp_files)
    try:
        assert filename() is None
        next(fi)
        assert filename() == tmp_files[0]
        assert lineno() == 1
        assert filelineno() == 1
        assert isfirstline() is True
        assert isstdin() is False
        assert fileno() >= 0
    finally:
        close()


# ---------- FileInput construction ----------

def test_fileinput_string_arg(tmp_files):
    fi = FileInput(tmp_files[0])
    assert fi._files == (tmp_files[0],)
    fi.close()


def test_fileinput_pathlike_arg(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hi\n")
    fi = FileInput(p)
    assert fi._files == (str(p),)
    fi.close()


def test_fileinput_none_uses_argv(monkeypatch, tmp_files):
    monkeypatch.setattr(sys, "argv", ["prog"] + tmp_files)
    fi = FileInput()
    assert fi._files == tuple(tmp_files)
    fi.close()


def test_fileinput_empty_uses_stdin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    fi = FileInput()
    assert fi._files == ("-",)
    fi.close()


def test_fileinput_invalid_mode():
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput([], mode="w")


def test_fileinput_inplace_with_openhook_raises(tmp_files):
    with pytest.raises(ValueError, match="cannot use an opening hook in inplace mode"):
        FileInput(tmp_files, inplace=True, openhook=lambda f, m: open(f, m))


def test_fileinput_openhook_not_callable(tmp_files):
    with pytest.raises(ValueError, match="openhook must be callable"):
        FileInput(tmp_files, openhook="not callable")


def test_fileinput_context_manager(tmp_files):
    with FileInput(tmp_files) as fi:
        assert isinstance(fi, FileInput)
        lines = list(fi)
    assert len(lines) == 5


def test_fileinput_iter_returns_self(tmp_files):
    fi = FileInput(tmp_files)
    assert iter(fi) is fi
    fi.close()


# ---------- iteration and line reading ----------

def test_iteration_over_files(tmp_files):
    fi = FileInput(tmp_files)
    lines = list(fi)
    assert lines == ["line1\n", "line2\n", "line3\n", "alpha\n", "beta\n"]
    fi.close()


def test_readline_method(tmp_files):
    fi = FileInput(tmp_files)
    assert fi.readline() == "line1\n"
    assert fi.readline() == "line2\n"
    fi.close()


def test_readline_returns_empty_at_end(tmp_files):
    fi = FileInput(tmp_files)
    for _ in range(5):
        fi.readline()
    assert fi.readline() == ""
    fi.close()


def test_nextfile_skips_remaining(tmp_files):
    fi = FileInput(tmp_files)
    assert next(fi) == "line1\n"
    fi.nextfile()
    assert next(fi) == "alpha\n"
    fi.close()


def test_nextfile_module_function(tmp_files):
    fi = input(tmp_files)
    try:
        assert next(fi) == "line1\n"
        nextfile()
        assert next(fi) == "alpha\n"
    finally:
        close()


def test_filename_tracking(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.filename() == tmp_files[0]
    fi.nextfile()
    next(fi)
    assert fi.filename() == tmp_files[1]
    fi.close()


def test_lineno_cumulative(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.lineno() == 1
    next(fi)
    assert fi.lineno() == 2
    fi.nextfile()
    next(fi)
    assert fi.lineno() == 3
    fi.close()


def test_filelineno_resets_per_file(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.filelineno() == 1
    next(fi)
    assert fi.filelineno() == 2
    fi.nextfile()
    next(fi)
    assert fi.filelineno() == 1
    fi.close()


def test_isfirstline(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.isfirstline() is True
    next(fi)
    assert fi.isfirstline() is False
    fi.close()


def test_isstdin_false_for_files(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.isstdin() is False
    fi.close()


def test_fileno_for_file(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    assert fi.fileno() >= 0
    fi.close()


def test_fileno_before_open(tmp_files):
    fi = FileInput(tmp_files)
    assert fi.fileno() == -1
    fi.close()


# ---------- stdin handling ----------

def test_stdin_reading(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\nworld\n"))
    fi = FileInput(["-"])
    lines = list(fi)
    assert lines == ["hello\n", "world\n"]
    assert fi.isstdin() is False
    fi.close()


def test_stdin_isstdin_during_read(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\nworld\n"))
    fi = FileInput(["-"])
    next(fi)
    assert fi.isstdin() is True
    fi.close()


def test_stdin_filename(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    fi = FileInput(["-"])
    next(fi)
    assert fi.filename() == "<stdin>"
    fi.close()


def test_stdin_binary_mode(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.BytesIO(b"abc\n"))
    fi = FileInput(["-"], mode="rb")
    lines = list(fi)
    assert lines == [b"abc\n"]
    fi.close()


# ---------- binary mode ----------

def test_binary_mode(tmp_files):
    fi = FileInput(tmp_files, mode="rb")
    lines = list(fi)
    assert lines == [b"line1\n", b"line2\n", b"line3\n", b"alpha\n", b"beta\n"]
    fi.close()


def test_binary_mode_empty_returns_bytes(monkeypatch):
    # Use an empty stdin so that _readline() returns b'' without touching
    # the real stdin (which pytest captures).
    monkeypatch.setattr(sys, "stdin", io.BytesIO(b""))
    fi = FileInput(["-"], mode="rb")
    assert fi._readline() == b""
    fi.close()


# ---------- inplace mode ----------

def test_inplace_writes_to_original(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\nb\n")
    fi = FileInput([str(p)], inplace=True)
    for line in fi:
        sys.stdout.write(line.upper())
    fi.close()
    assert p.read_text() == "A\nB\n"


def test_inplace_creates_backup(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\nb\n")
    fi = FileInput([str(p)], inplace=True, backup=".orig")
    for line in fi:
        sys.stdout.write(line)
    fi.close()
    backup = tmp_path / "inplace.txt.orig"
    assert backup.exists()
    assert backup.read_text() == "a\nb\n"


def test_inplace_backup_removed_when_no_backup(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\n")
    fi = FileInput([str(p)], inplace=True)
    for line in fi:
        sys.stdout.write(line)
    fi.close()
    assert not (tmp_path / "inplace.txt.bak").exists()


def test_inplace_restores_stdout(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\n")
    original_stdout = sys.stdout
    fi = FileInput([str(p)], inplace=True)
    for line in fi:
        sys.stdout.write(line)
    fi.close()
    assert sys.stdout is original_stdout


# ---------- openhook ----------

def test_openhook_called(tmp_files):
    calls = []

    def hook(fname, mode):
        calls.append((fname, mode))
        return open(fname, mode)

    fi = FileInput(tmp_files, openhook=hook)
    list(fi)
    fi.close()
    assert len(calls) == 2
    assert calls[0][0] == tmp_files[0]


def test_openhook_with_encoding(tmp_files):
    calls = []

    def hook(fname, mode, encoding=None, errors=None):
        calls.append((fname, mode, encoding, errors))
        return open(fname, mode, encoding=encoding, errors=errors)

    fi = FileInput(tmp_files, openhook=hook, encoding="utf-8")
    list(fi)
    fi.close()
    assert calls[0][2] == "utf-8"


def test_hook_encoded(tmp_files):
    hook = hook_encoded("utf-8")
    fi = FileInput(tmp_files, openhook=hook)
    lines = list(fi)
    assert lines[0] == "line1\n"
    fi.close()


def test_hook_encoded_with_errors(tmp_files):
    hook = hook_encoded("utf-8", errors="replace")
    fi = FileInput(tmp_files, openhook=hook)
    lines = list(fi)
    assert lines[0] == "line1\n"
    fi.close()


# ---------- hook_compressed ----------

def test_hook_compressed_plain(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_text("hello\n")
    stream = hook_compressed(str(p), "r")
    assert stream.read() == "hello\n"
    stream.close()


def test_hook_compressed_gz(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(str(p), "wt") as f:
        f.write("compressed\n")
    stream = hook_compressed(str(p), "r")
    assert stream.read() == "compressed\n"
    stream.close()


def test_hook_compressed_bz2(tmp_path):
    p = tmp_path / "data.bz2"
    with bz2.open(str(p), "wt") as f:
        f.write("bzipped\n")
    stream = hook_compressed(str(p), "r")
    assert stream.read() == "bzipped\n"
    stream.close()


def test_hook_compressed_binary_gz(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(str(p), "wb") as f:
        f.write(b"bytes\n")
    stream = hook_compressed(str(p), "rb")
    assert stream.read() == b"bytes\n"
    stream.close()


def test_hook_compressed_with_encoding(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(str(p), "wt", encoding="utf-8") as f:
        f.write("héllo\n")
    stream = hook_compressed(str(p), "r", encoding="utf-8")
    assert stream.read() == "héllo\n"
    stream.close()


# ---------- misc ----------

def test_class_getitem():
    alias = FileInput[str]
    assert alias is not None


def test_del_closes_file(tmp_files):
    fi = FileInput(tmp_files)
    next(fi)
    fi.__del__()
    assert fi._file is None


def test_close_clears_files(tmp_files):
    fi = FileInput(tmp_files)
    fi.close()
    assert fi._files == ()


def test_empty_file_list_returns_empty(monkeypatch):
    # FileInput([]) falls back to ('-',) which reads stdin. Provide an
    # empty stdin so iteration terminates immediately.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    fi = FileInput([])
    assert list(fi) == []
    fi.close()


def test_multiple_nextfile_calls(tmp_files):
    fi = FileInput(tmp_files)
    fi.nextfile()
    fi.nextfile()
    assert fi._file is None
    fi.close()