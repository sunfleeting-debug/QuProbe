"""Deterministic pytest unit tests for the stdlib ``fileinput`` module."""

import bz2
import gzip
import io
import os
import sys

import pytest

import fileinput
from fileinput import (
    FileInput,
    close,
    filename,
    fileno,
    filelineno,
    hook_compressed,
    hook_encoded,
    input,
    isfirstline,
    isstdin,
    lineno,
    nextfile,
)


@pytest.fixture(autouse=True)
def _clean_state():
    """Ensure the module-level state is reset around every test."""
    fileinput.close()
    yield
    fileinput.close()


@pytest.fixture
def make_files(tmp_path):
    def _make(*contents, names=None):
        paths = []
        for i, content in enumerate(contents):
            name = names[i] if names else "f%d.txt" % i
            p = tmp_path / name
            p.write_text(content, encoding="utf-8")
            paths.append(str(p))
        return paths
    return _make


# ---------------------------------------------------------------------------
# Module-level function error handling (no active input)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("func", [nextfile, filename, lineno, filelineno,
                                  fileno, isfirstline, isstdin])
def test_module_functions_require_active_input(func):
    with pytest.raises(RuntimeError, match="no active input"):
        func()


def test_close_without_active_input_is_noop():
    # Should not raise.
    close()
    close()


# ---------------------------------------------------------------------------
# Basic iteration
# ---------------------------------------------------------------------------

def test_input_returns_fileinput_instance(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths)
    assert isinstance(fi, FileInput)
    assert fi is fileinput._state


def test_iterate_single_file(make_files):
    paths = make_files("a\nb\nc\n")
    lines = list(input(paths))
    assert lines == ["a\n", "b\n", "c\n"]


def test_iterate_multiple_files(make_files):
    paths = make_files("a\nb\n", "c\n")
    lines = list(input(paths))
    assert lines == ["a\n", "b\n", "c\n"]


def test_single_string_filename(make_files):
    (path,) = make_files("only\n")
    assert list(input(path)) == ["only\n"]


def test_pathlike_filename(make_files, tmp_path):
    p = tmp_path / "pl.txt"
    p.write_text("x\n", encoding="utf-8")
    assert list(input(p)) == ["x\n"]


def test_last_line_without_newline(make_files):
    paths = make_files("a\nb")
    assert list(input(paths)) == ["a\n", "b"]


def test_empty_file_is_skipped(make_files):
    paths = make_files("", "a\n")
    assert list(input(paths)) == ["a\n"]


def test_all_empty_files(make_files):
    paths = make_files("", "")
    assert list(input(paths)) == []


def test_input_already_active_raises(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    next(iter(fi))  # opens the file so _state._file is set
    with pytest.raises(RuntimeError, match="input\\(\\) already active"):
        input(paths)


def test_input_after_close_works(make_files):
    paths = make_files("a\n")
    list(input(paths))
    close()
    assert list(input(paths)) == ["a\n"]


# ---------------------------------------------------------------------------
# State query functions
# ---------------------------------------------------------------------------

def test_filename_lineno_tracking(make_files):
    paths = make_files("a\nb\n", "c\n")
    fi = input(paths)
    assert filename() is None
    assert lineno() == 0
    assert filelineno() == 0
    assert isfirstline() is False

    it = iter(fi)
    next(it)
    assert filename() == paths[0]
    assert lineno() == 1
    assert filelineno() == 1
    assert isfirstline() is True

    next(it)
    assert lineno() == 2
    assert filelineno() == 2
    assert isfirstline() is False

    next(it)
    assert filename() == paths[1]
    assert lineno() == 3
    assert filelineno() == 1
    assert isfirstline() is True


def test_lineno_after_exhaustion(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths)
    list(fi)
    assert filename() == paths[0]
    assert lineno() == 2
    assert filelineno() == 2


def test_isstdin_false_for_files(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    next(iter(fi))
    assert isstdin() is False


def test_fileno_returns_int(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    next(iter(fi))
    assert isinstance(fileno(), int)
    assert fileno() >= 0


def test_fileno_before_open_is_minus_one(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    assert fi.fileno() == -1


# ---------------------------------------------------------------------------
# readline / __getitem__ / __iter__
# ---------------------------------------------------------------------------

def test_readline_method(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths)
    assert fi.readline() == "a\n"
    assert fi.readline() == "b\n"
    assert fi.readline() == ""


def test_iter_returns_self(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    assert iter(fi) is fi


# ---------------------------------------------------------------------------
# nextfile
# ---------------------------------------------------------------------------

def test_nextfile_skips_rest_of_file(make_files):
    paths = make_files("a\nb\nc\n", "d\ne\n")
    fi = input(paths)
    it = iter(fi)
    assert next(it) == "a\n"
    nextfile()
    assert next(it) == "d\n"
    assert filename() == paths[1]
    assert lineno() == 2


def test_nextfile_before_first_line_no_effect(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths)
    nextfile()
    assert list(fi) == ["a\n", "b\n"]


def test_nextfile_after_exhaustion_no_effect(make_files):
    paths = make_files("a\n")
    fi = input(paths)
    list(fi)
    nextfile()
    assert filename() == paths[0]


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

def test_context_manager(make_files):
    paths = make_files("a\nb\n")
    with input(paths) as fi:
        assert list(fi) == ["a\n", "b\n"]
    assert fi._files == ()


def test_fileinput_context_manager_direct(make_files):
    paths = make_files("a\n")
    with FileInput(paths) as fi:
        assert list(fi) == ["a\n"]


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

def test_invalid_mode_raises(make_files):
    paths = make_files("a\n")
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput(paths, mode="w")


def test_openhook_with_inplace_raises(make_files):
    paths = make_files("a\n")
    with pytest.raises(ValueError, match="cannot use an opening hook in inplace mode"):
        FileInput(paths, inplace=True, openhook=lambda f, m: open(f, m))


def test_openhook_not_callable_raises(make_files):
    paths = make_files("a\n")
    with pytest.raises(ValueError, match="openhook must be callable"):
        FileInput(paths, openhook="not callable")


def test_files_none_uses_argv(make_files, monkeypatch):
    paths = make_files("a\n")
    monkeypatch.setattr(sys, "argv", ["prog"] + paths)
    assert list(FileInput()) == ["a\n"]


def test_files_empty_uses_stdin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("from stdin\n"))
    fi = FileInput()
    assert fi._files == ("-",)
    assert list(fi) == ["from stdin\n"]


# ---------------------------------------------------------------------------
# stdin handling
# ---------------------------------------------------------------------------

def test_dash_reads_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\nworld\n"))
    fi = input(["-"])
    it = iter(fi)
    assert next(it) == "hello\n"
    assert isstdin() is True
    assert filename() == "<stdin>"
    assert next(it) == "world\n"


def test_stdin_used_twice_second_empty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("only\n"))
    fi = input(["-", "-"])
    assert list(fi) == ["only\n"]


# ---------------------------------------------------------------------------
# openhook
# ---------------------------------------------------------------------------

def test_custom_openhook(make_files):
    paths = make_files("a\nb\n")
    calls = []

    def hook(fname, mode):
        calls.append((fname, mode))
        return open(fname, mode)

    fi = input(paths, openhook=hook)
    assert list(fi) == ["a\n", "b\n"]
    assert calls == [(paths[0], "r")]


def test_openhook_with_encoding(make_files):
    paths = make_files("a\n")
    seen = {}

    def hook(fname, mode, encoding=None, errors=None):
        seen["encoding"] = encoding
        seen["errors"] = errors
        return open(fname, mode, encoding=encoding, errors=errors)

    fi = input(paths, openhook=hook, encoding="utf-8")
    assert list(fi) == ["a\n"]
    assert seen["encoding"] == "utf-8"


def test_hook_encoded(make_files):
    paths = make_files("caf\u00e9\n")
    fi = input(paths, openhook=hook_encoded("utf-8"))
    assert list(fi) == ["caf\u00e9\n"]


# ---------------------------------------------------------------------------
# hook_compressed
# ---------------------------------------------------------------------------

def test_hook_compressed_gz(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("gz line\n")
    fi = input([str(p)], openhook=hook_compressed)
    assert list(fi) == ["gz line\n"]


def test_hook_compressed_bz2(tmp_path):
    p = tmp_path / "data.bz2"
    with bz2.open(p, "wt", encoding="utf-8") as f:
        f.write("bz2 line\n")
    fi = input([str(p)], openhook=hook_compressed)
    assert list(fi) == ["bz2 line\n"]


def test_hook_compressed_plain(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_text("plain\n", encoding="utf-8")
    fi = input([str(p)], openhook=hook_compressed)
    assert list(fi) == ["plain\n"]


def test_hook_compressed_binary_gz(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(p, "wb") as f:
        f.write(b"bin\n")
    fi = input([str(p)], mode="rb", openhook=hook_compressed)
    assert list(fi) == [b"bin\n"]


# ---------------------------------------------------------------------------
# binary mode
# ---------------------------------------------------------------------------

def test_binary_mode(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths, mode="rb")
    assert list(fi) == [b"a\n", b"b\n"]


def test_binary_mode_empty_returns_bytes(make_files):
    paths = make_files("")
    fi = input(paths, mode="rb")
    assert list(fi) == []


# ---------------------------------------------------------------------------
# inplace filtering
# ---------------------------------------------------------------------------

def test_inplace_filtering(tmp_path, capsys):
    p = tmp_path / "inplace.txt"
    p.write_text("a\nb\n", encoding="utf-8")
    with input([str(p)], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert p.read_text(encoding="utf-8") == "A\nB\n"
    # default backup removed
    assert not (tmp_path / "inplace.txt.bak").exists()


def test_inplace_with_backup(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\n", encoding="utf-8")
    with input([str(p)], inplace=True, backup=".orig") as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert p.read_text(encoding="utf-8") == "A\n"
    assert (tmp_path / "inplace.txt.orig").read_text(encoding="utf-8") == "a\n"


def test_inplace_restores_stdout(tmp_path):
    p = tmp_path / "inplace.txt"
    p.write_text("a\n", encoding="utf-8")
    original = sys.stdout
    with input([str(p)], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    assert sys.stdout is original


# ---------------------------------------------------------------------------
# error conditions
# ---------------------------------------------------------------------------

def test_missing_file_raises_oserror(tmp_path):
    missing = str(tmp_path / "nope.txt")
    fi = input([missing])
    with pytest.raises(OSError):
        list(fi)


def test_encoding_warning(monkeypatch, make_files):
    paths = make_files("a\n")
    if not sys.flags.warn_default_encoding:
        pytest.skip("interpreter not run with -X warn_default_encoding")
    with pytest.warns(EncodingWarning):
        FileInput(paths)


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------

def test_class_getitem():
    assert FileInput[str] is not None


def test_all_exports():
    for name in fileinput.__all__:
        assert hasattr(fileinput, name)


def test_close_resets_state(make_files):
    paths = make_files("a\n")
    input(paths)
    close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError):
        filename()


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

def test_fileno_stdin_stringio_returns_minus_one(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    fi = input(["-"])
    next(iter(fi))
    assert fi.fileno() == -1


def test_errors_parameter_replace(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes(b"\xff\xfe\n")
    fi = input([str(p)], encoding="utf-8", errors="replace")
    lines = list(fi)
    assert len(lines) == 1
    assert lines[0].endswith("\n")


def test_encoding_parameter_used(tmp_path):
    p = tmp_path / "enc.txt"
    p.write_bytes("caf\u00e9\n".encode("latin-1"))
    fi = input([str(p)], encoding="latin-1")
    assert list(fi) == ["caf\u00e9\n"]


def test_nextfile_returns_none(make_files):
    paths = make_files("a\nb\n")
    fi = input(paths)
    next(iter(fi))
    assert nextfile() is None


def test_close_method_on_instance(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths)
    next(iter(fi))
    fi.close()
    assert fi._files == ()
    assert fi._file is None


def test_del_closes_file(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths)
    next(iter(fi))
    fi.__del__()
    assert fi._file is None


def test_iteration_after_close_is_empty(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths)
    fi.close()
    assert list(fi) == []


def test_readline_after_exhaustion_returns_empty(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths)
    assert fi.readline() == "a\n"
    assert fi.readline() == ""
    assert fi.readline() == ""


def test_binary_readline(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths, mode="rb")
    assert fi.readline() == b"a\n"
    assert fi.readline() == b""


def test_multiple_files_lineno_cumulative(make_files):
    paths = make_files("a\nb\nc\n", "d\n")
    fi = input(paths)
    linenos = []
    for _ in fi:
        linenos.append(lineno())
    assert linenos == [1, 2, 3, 4]


def test_filelineno_resets_per_file(make_files):
    paths = make_files("a\nb\n", "c\n")
    fi = input(paths)
    fls = []
    for _ in fi:
        fls.append(filelineno())
    assert fls == [1, 2, 1]


def test_isfirstline_per_file(make_files):
    paths = make_files("a\nb\n", "c\n")
    fi = input(paths)
    firsts = []
    for _ in fi:
        firsts.append(isfirstline())
    assert firsts == [True, False, True]


def test_stdin_filename_is_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    fi = input(["-"])
    next(iter(fi))
    assert filename() == "<stdin>"
    assert isstdin() is True


def test_mixed_stdin_and_file(monkeypatch, make_files):
    paths = make_files("file\n")
    monkeypatch.setattr(sys, "stdin", io.StringIO("stdin\n"))
    fi = input(["-", paths[0]])
    assert list(fi) == ["stdin\n", "file\n"]


def test_inplace_disabled_for_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    fi = input(["-"], inplace=True)
    assert list(fi) == ["x\n"]


def test_openhook_ignored_for_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    called = []

    def hook(fname, mode):
        called.append(fname)
        return open(fname, mode)

    fi = input(["-"], openhook=hook)
    assert list(fi) == ["x\n"]
    assert called == []


def test_hook_compressed_unknown_ext_plain(tmp_path):
    p = tmp_path / "data.xyz"
    p.write_text("plain\n", encoding="utf-8")
    fi = input([str(p)], openhook=hook_compressed)
    assert list(fi) == ["plain\n"]


def test_hook_encoded_errors(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes(b"\xff\n")
    fi = input([str(p)], openhook=hook_encoded("utf-8", errors="replace"))
    lines = list(fi)
    assert len(lines) == 1


def test_write_mode_derived_from_read_mode(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths, mode="rb")
    assert fi._write_mode == "wb"
    fi2 = FileInput(paths, mode="r")
    assert fi2._write_mode == "w"


def test_files_tuple_conversion(make_files):
    paths = make_files("a\n", "b\n")
    fi = FileInput(paths)
    assert fi._files == tuple(paths)


def test_inplace_backup_default_removed(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x\n", encoding="utf-8")
    with input([str(p)], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    assert not (tmp_path / "f.txt.bak").exists()


def test_inplace_multiple_files(tmp_path):
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_text("a\n", encoding="utf-8")
    p2.write_text("b\n", encoding="utf-8")
    with input([str(p1), str(p2)], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert p1.read_text(encoding="utf-8") == "A\n"
    assert p2.read_text(encoding="utf-8") == "B\n"


def test_lineno_before_read_is_zero(make_files):
    paths = make_files("a\n")
    fi = FileInput(paths)
    assert fi.lineno() == 0
    assert fi.filelineno() == 0
    assert fi.filename() is None
    assert fi.isfirstline() is False
    assert fi.isstdin() is False
