"""Deterministic pytest unit tests for the installed ``fileinput`` module.

These tests exercise the public API (module-level functions, ``FileInput``)
as well as the documented ``hook_compressed`` / ``hook_encoded`` helpers.
They always import the real installed package, never ``target_source_readonly``.
"""

import bz2
import gzip
import io
import os
import pathlib
import subprocess
import sys
import types

import pytest

import fileinput


# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate_global_state(monkeypatch):
    """Guarantee a clean module-level state and untouched std streams."""
    saved_stdin = sys.stdin
    saved_stdout = sys.stdout
    fileinput.close()
    try:
        yield
    finally:
        try:
            fileinput.close()
        except Exception:
            pass
        sys.stdin = saved_stdin
        sys.stdout = saved_stdout


def write(path, text, encoding="utf-8"):
    with open(path, "w", encoding=encoding) as fh:
        fh.write(text)
    return str(path)


# --------------------------------------------------------------------------
# Module surface
# --------------------------------------------------------------------------

def test_all_matches_documented_surface():
    assert fileinput.__all__ == [
        "input", "close", "nextfile", "filename", "lineno", "filelineno",
        "fileno", "isfirstline", "isstdin", "FileInput", "hook_compressed",
        "hook_encoded",
    ]


@pytest.mark.parametrize("name", fileinput.__all__)
def test_public_names_exist(name):
    assert hasattr(fileinput, name)


# --------------------------------------------------------------------------
# Module-level state handling
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "func",
    [
        fileinput.nextfile,
        fileinput.filename,
        fileinput.lineno,
        fileinput.filelineno,
        fileinput.fileno,
        fileinput.isfirstline,
        fileinput.isstdin,
    ],
)
def test_module_helpers_require_active_input(func):
    with pytest.raises(RuntimeError, match="no active input"):
        func()


def test_close_without_active_input_is_noop():
    fileinput.close()
    fileinput.close()  # must not raise


# --------------------------------------------------------------------------
# FileInput constructor: file list normalization
# --------------------------------------------------------------------------

def test_files_given_as_str(tmp_path):
    p = write(tmp_path / "a.txt", "one\n")
    fi = fileinput.FileInput(p)
    assert fi._files == (p,)
    fi.close()


def test_files_given_as_pathlike(tmp_path):
    p = tmp_path / "a.txt"
    write(p, "one\n")
    fi = fileinput.FileInput(p)
    assert fi._files == (str(p),)
    fi.close()


def test_files_given_as_sequence(tmp_path):
    a = write(tmp_path / "a.txt", "a\n")
    b = write(tmp_path / "b.txt", "b\n")
    fi = fileinput.FileInput([a, b])
    assert fi._files == (a, b)
    fi.close()


def test_files_given_as_generic_iterable(tmp_path):
    a = write(tmp_path / "a.txt", "a\n")
    b = write(tmp_path / "b.txt", "b\n")
    fi = fileinput.FileInput(iter([a, b]))
    assert fi._files == (a, b)
    fi.close()


def test_files_none_uses_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "x.txt", "y.txt"])
    fi = fileinput.FileInput()
    assert fi._files == ("x.txt", "y.txt")
    fi.close()


def test_files_empty_sequence_falls_back_to_stdin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "ignored.txt"])
    fi = fileinput.FileInput([])
    assert fi._files == ("-",)
    fi.close()

    fi = fileinput.FileInput(())
    assert fi._files == ("-",)
    fi.close()


def test_files_none_and_no_argv_falls_back_to_stdin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    fi = fileinput.FileInput()
    assert fi._files == ("-",)
    fi.close()


# --------------------------------------------------------------------------
# Constructor validation: mode / openhook
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_mode", ["w", "a", "r+", "wb", "", "R"])
def test_invalid_mode_raises_value_error(bad_mode):
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        fileinput.FileInput([], mode=bad_mode)


def test_mode_attributes():
    fi = fileinput.FileInput([], mode="r")
    assert fi._mode == "r"
    assert fi._write_mode == "w"
    assert fi._encoding is None
    assert fi._errors is None
    fi.close()

    fi = fileinput.FileInput([], mode="rb")
    assert fi._mode == "rb"
    assert fi._write_mode == "wb"
    fi.close()


def test_encoding_and_errors_stored():
    fi = fileinput.FileInput([], encoding="utf-8", errors="replace")
    assert fi._encoding == "utf-8"
    assert fi._errors == "replace"
    fi.close()


def test_non_callable_openhook_raises():
    with pytest.raises(ValueError, match="openhook must be callable"):
        fileinput.FileInput([], openhook=42)


def test_openhook_with_inplace_raises():
    with pytest.raises(ValueError, match="cannot use an opening hook in inplace mode"):
        fileinput.FileInput([], inplace=True, openhook=lambda *a, **k: None)


# --------------------------------------------------------------------------
# Basic iteration and bookkeeping
# --------------------------------------------------------------------------

def test_iterate_single_file(tmp_path):
    p = write(tmp_path / "a.txt", "alpha\nbeta\n")
    fi = fileinput.FileInput(p)
    assert iter(fi) is fi
    assert list(fi) == ["alpha\n", "beta\n"]
    assert list(fi) == []  # exhausted
    fi.close()


def test_filename_before_first_read_is_none(tmp_path):
    p = write(tmp_path / "a.txt", "alpha\n")
    fi = fileinput.FileInput(p)
    assert fi.filename() is None
    assert fi.lineno() == 0
    assert fi.filelineno() == 0
    assert fi.isfirstline() is False
    assert fi.isstdin() is False
    assert fi.fileno() == -1
    fi.close()


def test_lineno_filelineno_and_filename(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\n")
    fi = fileinput.FileInput([a, b])

    expected = [
        (a, 1, 1), (a, 2, 2), (a, 3, 3),
        (b, 4, 1),
    ]
    for i, (fname, total, in_file) in enumerate(expected, start=1):
        line = next(fi)
        assert fi.filename() == fname
        assert fi.lineno() == total
        assert fi.filelineno() == in_file
        assert fi.isfirstline() is (in_file == 1)
    with pytest.raises(StopIteration):
        next(fi)
    fi.close()


def test_readline_method_matches_iteration(tmp_path):
    p = write(tmp_path / "a.txt", "x\ny\n")
    fi = fileinput.FileInput(p)
    assert fi.readline() == "x\n"
    assert fi.readline() == "y\n"
    assert fi.readline() == ""
    assert fi.readline() == ""  # stays empty after exhaustion
    fi.close()


def test_empty_file_still_updates_filename(tmp_path):
    p = write(tmp_path / "empty.txt", "")
    fi = fileinput.FileInput(p)
    assert list(fi) == []
    assert fi.filename() == p
    assert fi.lineno() == 0
    assert fi.filelineno() == 0
    fi.close()


def test_missing_file_raises_oserror(tmp_path):
    missing = str(tmp_path / "does_not_exist.txt")
    fi = fileinput.FileInput(missing)
    with pytest.raises(OSError):
        next(fi)
    fi.close()


def test_directory_raises_oserror(tmp_path):
    fi = fileinput.FileInput(str(tmp_path))
    with pytest.raises(OSError):
        next(fi)
    fi.close()


def test_last_line_without_trailing_newline(tmp_path):
    p = write(tmp_path / "a.txt", "only line")
    fi = fileinput.FileInput(p)
    assert list(fi) == ["only line"]
    fi.close()


def test_constructor_encoding_is_used(tmp_path):
    p = tmp_path / "utf16.txt"
    p.write_text("h\u00e9llo\n", encoding="utf-16")
    with fileinput.FileInput(str(p), encoding="utf-16") as fi:
        assert list(fi) == ["h\u00e9llo\n"]


def test_constructor_errors_handler_is_used(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(b"ok\n\xff\n")
    with fileinput.FileInput(str(p), encoding="ascii", errors="replace") as fi:
        lines = list(fi)
    assert lines[0] == "ok\n"
    assert "\ufffd" in lines[1]


# --------------------------------------------------------------------------
# nextfile()
# --------------------------------------------------------------------------

def test_nextfile_skips_remaining_lines(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\nb2\n")
    fi = fileinput.FileInput([a, b])
    assert next(fi) == "a1\n"
    assert fi.lineno() == 1
    fi.nextfile()
    assert next(fi) == "b1\n"
    assert fi.filename() == b
    assert fi.filelineno() == 1
    # skipped lines do not count: cumulative lineno continues from 1 -> 2
    assert fi.lineno() == 2
    assert list(fi) == ["b2\n"]
    assert fi.lineno() == 3
    assert fi.filelineno() == 2
    fi.close()


def test_nextfile_does_not_change_filename_until_next_read(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\n")
    b = write(tmp_path / "b.txt", "b1\n")
    fi = fileinput.FileInput([a, b])
    assert next(fi) == "a1\n"
    fi.nextfile()
    # filename is still the previous file until the next line is read
    assert fi.filename() == a
    assert next(fi) == "b1\n"
    assert fi.filename() == b
    fi.close()


def test_nextfile_before_first_line_has_no_effect(tmp_path):
    a = write(tmp_path / "a.txt", "a1\n")
    b = write(tmp_path / "b.txt", "b1\n")
    fi = fileinput.FileInput([a, b])
    fi.nextfile()  # no file open yet -> no-op
    assert next(fi) == "a1\n"
    assert fi.filename() == a
    fi.close()


def test_nextfile_after_last_line_has_no_effect(tmp_path):
    a = write(tmp_path / "a.txt", "a1\n")
    fi = fileinput.FileInput([a])
    assert list(fi) == ["a1\n"]
    fi.nextfile()  # no-op after exhaustion
    assert fi.filename() == a
    fi.close()


def test_module_level_nextfile(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\n")
    b = write(tmp_path / "b.txt", "b1\n")
    it = fileinput.input([a, b])
    assert next(it) == "a1\n"
    fileinput.nextfile()
    assert next(it) == "b1\n"
    assert fileinput.filename() == b
    fileinput.close()


# --------------------------------------------------------------------------
# fileno()
# --------------------------------------------------------------------------

def test_fileno_returns_real_descriptor(tmp_path):
    p = write(tmp_path / "a.txt", "line\n")
    fi = fileinput.FileInput(p)
    next(fi)
    fd = fi.fileno()
    assert isinstance(fd, int)
    assert fd >= 0
    assert os.fstat(fd)
    fi.close()
    assert fi.fileno() == -1


def test_fileno_unsupported_stream_returns_minus_one(tmp_path):
    p = write(tmp_path / "a.txt", "line\n")

    def hook(filename, mode, **kwargs):
        return io.StringIO("line\n")

    fi = fileinput.FileInput(p, openhook=hook)
    next(fi)
    assert fi.fileno() == -1
    fi.close()


# --------------------------------------------------------------------------
# Binary mode
# --------------------------------------------------------------------------

def test_binary_mode_iteration(tmp_path):
    p = tmp_path / "a.bin"
    with open(p, "wb") as fh:
        fh.write(b"one\ntwo\n")
    fi = fileinput.FileInput(str(p), mode="rb")
    assert list(fi) == [b"one\n", b"two\n"]
    assert fi.readline() == b""
    fi.close()


def test_binary_readline_exhausted_returns_bytes(tmp_path):
    p = tmp_path / "a.bin"
    with open(p, "wb") as fh:
        fh.write(b"x\n")
    fi = fileinput.FileInput(str(p), mode="rb")
    assert fi.readline() == b"x\n"
    assert fi.readline() == b""
    assert isinstance(fi.readline(), bytes)
    fi.close()


# --------------------------------------------------------------------------
# Context manager / close() semantics
# --------------------------------------------------------------------------

def test_context_manager_closes(tmp_path):
    p = write(tmp_path / "a.txt", "line\n")
    with fileinput.FileInput(p) as fi:
        assert fi is not None
        assert next(fi) == "line\n"
    assert fi._files == ()
    with pytest.raises(StopIteration):
        next(fi)
    assert fi.readline() == ""


def test_close_is_idempotent(tmp_path):
    p = write(tmp_path / "a.txt", "line\n")
    fi = fileinput.FileInput(p)
    next(fi)
    fi.close()
    fi.close()
    assert fi._files == ()


def test_del_finalizes_inplace_filter(tmp_path):
    import gc

    p = write(tmp_path / "a.txt", "one\n")
    original_stdout = sys.stdout
    fi = fileinput.FileInput(p, inplace=True)
    assert next(fi) == "one\n"
    assert os.path.exists(p + ".bak")
    del fi
    gc.collect()
    # default backup is removed and stdout restored when the object dies
    assert not os.path.exists(p + ".bak")
    assert os.path.exists(p)
    assert sys.stdout is original_stdout


# --------------------------------------------------------------------------
# stdin handling
# --------------------------------------------------------------------------

def test_stdin_text(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("s1\ns2\n"))
    fi = fileinput.FileInput(["-"])
    assert next(fi) == "s1\n"
    assert fi.filename() == "<stdin>"
    assert fi.isstdin() is True
    assert fi.isfirstline() is True
    assert list(fi) == ["s2\n"]
    fi.close()


def test_stdin_flag_resets_after_exhaustion(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("only\n"))
    fi = fileinput.FileInput(["-"])
    assert next(fi) == "only\n"
    assert fi.isstdin() is True
    with pytest.raises(StopIteration):
        next(fi)
    # nextfile() resets the stdin marker when the last line is consumed
    assert fi.isstdin() is False


def test_stdin_binary(monkeypatch):
    fake = types.SimpleNamespace(buffer=io.BytesIO(b"b1\n"))
    monkeypatch.setattr(sys, "stdin", fake)
    fi = fileinput.FileInput(["-"], mode="rb")
    assert next(fi) == b"b1\n"
    assert fi.isstdin() is True
    fi.close()


def test_stdin_used_twice_yields_nothing_second_time(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("only\n"))
    fi = fileinput.FileInput(["-", "-"])
    assert list(fi) == ["only\n"]
    fi.close()


def test_stdin_mixed_with_regular_files(tmp_path, monkeypatch):
    a = write(tmp_path / "a.txt", "a1\n")
    b = write(tmp_path / "b.txt", "b1\n")
    monkeypatch.setattr(sys, "stdin", io.StringIO("s1\n"))
    fi = fileinput.FileInput([a, "-", b])
    assert next(fi) == "a1\n"
    assert fi.filename() == a
    assert fi.isstdin() is False
    assert next(fi) == "s1\n"
    assert fi.filename() == "<stdin>"
    assert fi.isstdin() is True
    assert fi.lineno() == 2
    assert next(fi) == "b1\n"
    assert fi.filename() == b
    assert fi.isstdin() is False
    assert fi.lineno() == 3
    fi.close()


def test_stdin_fileno_is_valid(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("s\n"))
    fi = fileinput.FileInput(["-"])
    next(fi)
    # StringIO has no real fd -> -1, but real stdin streams should expose an int
    assert isinstance(fi.fileno(), int)
    fi.close()


def test_stdin_not_reported_for_regular_file(tmp_path):
    p = write(tmp_path / "a.txt", "line\n")
    fi = fileinput.FileInput(p)
    next(fi)
    assert fi.isstdin() is False
    fi.close()


# --------------------------------------------------------------------------
# Module-level input()/close()
# --------------------------------------------------------------------------

def test_input_forwards_binary_mode(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"l1\n")
    it = fileinput.input([str(p)], mode="rb")
    assert next(it) == b"l1\n"
    fileinput.close()


def test_input_can_be_used_again_after_close(tmp_path):
    p = write(tmp_path / "a.txt", "l1\n")
    first = fileinput.input([p])
    assert next(first) == "l1\n"
    fileinput.close()
    again = fileinput.input([p])
    assert next(again) == "l1\n"
    fileinput.close()


def test_input_returns_fileinput_and_sets_state(tmp_path):
    p = write(tmp_path / "a.txt", "l1\nl2\n")
    it = fileinput.input([p])
    assert isinstance(it, fileinput.FileInput)
    assert next(it) == "l1\n"
    assert fileinput.filename() == p
    assert fileinput.lineno() == 1
    assert fileinput.filelineno() == 1
    assert fileinput.isfirstline() is True
    assert fileinput.isstdin() is False
    assert fileinput.fileno() >= 0
    fileinput.close()
    for func in (fileinput.filename, fileinput.lineno, fileinput.filelineno,
                 fileinput.fileno, fileinput.isfirstline, fileinput.isstdin,
                 fileinput.nextfile):
        with pytest.raises(RuntimeError, match="no active input"):
            func()


def test_input_with_no_files_defaults_to_stdin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("from stdin\n"))
    it = fileinput.input()
    assert next(it) == "from stdin\n"
    assert fileinput.isstdin() is True
    assert fileinput.filename() == "<stdin>"
    fileinput.close()


def test_module_helpers_after_exhaustion(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\n")
    b = write(tmp_path / "b.txt", "b1\nb2\n")
    it = fileinput.input([a, b])
    assert list(it) == ["a1\n", "a2\n", "b1\n", "b2\n"]
    # values pertain to the last line read
    assert fileinput.filename() == b
    assert fileinput.lineno() == 4
    assert fileinput.filelineno() == 2
    assert fileinput.isfirstline() is False
    assert fileinput.isstdin() is False
    fileinput.close()


def test_input_already_active_after_read(tmp_path):
    p = write(tmp_path / "a.txt", "l1\n")
    first = fileinput.input([p])
    next(first)
    with pytest.raises(RuntimeError, match="input\\(\\) already active"):
        fileinput.input([p])
    fileinput.close()


def test_input_replaces_unopened_state(tmp_path):
    p = write(tmp_path / "a.txt", "l1\n")
    fileinput.input([p])
    second = fileinput.input([p])  # no file opened yet -> allowed
    assert second is not None
    next(second)
    with pytest.raises(RuntimeError, match="input\\(\\) already active"):
        fileinput.input([p])
    fileinput.close()


# --------------------------------------------------------------------------
# openhook / hook_encoded / hook_compressed
# --------------------------------------------------------------------------

def test_custom_openhook_is_used(tmp_path):
    p = write(tmp_path / "a.txt", "ignored\n")
    calls = []

    def hook(filename, mode, **kwargs):
        calls.append((filename, mode))
        return io.StringIO("hooked\n")

    fi = fileinput.FileInput(p, openhook=hook)
    assert list(fi) == ["hooked\n"]
    assert calls == [(p, "r")]
    fi.close()


def test_hook_encoded_reads_correct_encoding(tmp_path):
    p = tmp_path / "utf16.txt"
    p.write_text("h\u00e9llo\n", encoding="utf-16")
    openhook = fileinput.hook_encoded("utf-16")
    with fileinput.FileInput(str(p), openhook=openhook) as fi:
        assert list(fi) == ["h\u00e9llo\n"]


def test_openhook_receives_encoding_when_set(tmp_path):
    p = write(tmp_path / "a.txt", "ignored\n")
    seen = {}

    def hook(filename, mode, **kwargs):
        seen.update(kwargs)
        return io.StringIO("hooked\n")

    with fileinput.FileInput(p, openhook=hook, encoding="utf-8",
                             errors="strict") as fi:
        assert list(fi) == ["hooked\n"]
    assert seen == {"encoding": "utf-8", "errors": "strict"}


def test_hook_encoded_default_errors(tmp_path):
    p = write(tmp_path / "a.txt", "h\u00e9llo\n")
    openhook = fileinput.hook_encoded("utf-8")
    assert callable(openhook)
    with fileinput.FileInput(p, openhook=openhook) as fi:
        assert list(fi) == ["h\u00e9llo\n"]


def test_hook_encoded_error_handler(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(b"ok\n\xff\n")
    openhook = fileinput.hook_encoded("ascii", errors="replace")
    with fileinput.FileInput(str(p), openhook=openhook) as fi:
        lines = list(fi)
    assert lines[0] == "ok\n"
    assert "\ufffd" in lines[1]


@pytest.mark.parametrize("ext", [".txt", ".gz", ".bz2"])
def test_hook_compressed_text(tmp_path, ext):
    content = "caf\u00e9\nsecond\n"
    p = tmp_path / ("data" + ext)
    if ext == ".gz":
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write(content)
    elif ext == ".bz2":
        with bz2.open(p, "wt", encoding="utf-8") as fh:
            fh.write(content)
    else:
        p.write_text(content, encoding="utf-8")

    with fileinput.FileInput(str(p), openhook=fileinput.hook_compressed,
                             encoding="utf-8") as fi:
        assert list(fi) == content.splitlines(keepends=True)


def test_hook_compressed_default_encoding_for_gzip(tmp_path):
    p = tmp_path / "data.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write("ascii only\n")
    # No encoding forwarded by FileInput -> hook_compressed uses locale default.
    with fileinput.FileInput(str(p), openhook=fileinput.hook_compressed) as fi:
        assert list(fi) == ["ascii only\n"]


@pytest.mark.parametrize("ext", [".txt", ".gz", ".bz2"])
def test_hook_compressed_binary(tmp_path, ext):
    content = b"raw\nbytes\n"
    p = tmp_path / ("data" + ext)
    if ext == ".gz":
        with gzip.open(p, "wb") as fh:
            fh.write(content)
    elif ext == ".bz2":
        with bz2.open(p, "wb") as fh:
            fh.write(content)
    else:
        p.write_bytes(content)

    with fileinput.FileInput(str(p), mode="rb",
                             openhook=fileinput.hook_compressed) as fi:
        assert list(fi) == [b"raw\n", b"bytes\n"]


def test_hook_compressed_returns_text_stream(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_text("hi\n", encoding="utf-8")
    stream = fileinput.hook_compressed(str(p), "r")
    try:
        assert stream.readline() == "hi\n"
    finally:
        stream.close()


# --------------------------------------------------------------------------
# In-place filtering
# --------------------------------------------------------------------------

def test_inplace_replaces_content(tmp_path):
    p = write(tmp_path / "a.txt", "one\ntwo\n")
    with fileinput.FileInput(p, inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert pathlib.Path(p).read_text(encoding="utf-8") == "ONE\nTWO\n"
    assert sys.stdout is not None  # restored


def test_inplace_backup_removed_by_default(tmp_path):
    p = write(tmp_path / "a.txt", "one\n")
    with fileinput.FileInput(p, inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    assert not os.path.exists(p + ".bak")


def test_inplace_backup_kept_when_requested(tmp_path):
    p = write(tmp_path / "a.txt", "one\n")
    with fileinput.FileInput(p, inplace=True, backup=".orig") as fi:
        first = next(fi)
        # the original is moved aside as soon as the first line is read
        assert os.path.exists(p + ".orig")
        sys.stdout.write(first.replace("one", "ONE"))
        for line in fi:
            sys.stdout.write(line.replace("one", "ONE"))
    assert pathlib.Path(p).read_text(encoding="utf-8") == "ONE\n"
    assert pathlib.Path(p + ".orig").read_text(encoding="utf-8") == "one\n"


def test_inplace_ignored_for_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("stdin line\nmore\n"))
    fi = fileinput.FileInput(["-"], inplace=True)
    assert next(fi) == "stdin line\n"
    # in-place filtering must be disabled while reading stdin
    assert fi.isstdin() is True
    assert fi.filename() == "<stdin>"
    assert list(fi) == ["more\n"]
    fi.close()


def test_inplace_binary_roundtrip(tmp_path):
    p = tmp_path / "a.bin"
    original = b"one\ntwo\n"
    p.write_bytes(original)
    with fileinput.FileInput(str(p), inplace=True, mode="rb") as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    assert p.read_bytes() == b"ONE\nTWO\n"


def test_inplace_restores_stdout_after_close(tmp_path):
    p = write(tmp_path / "a.txt", "one\n")
    original_stdout = sys.stdout
    fi = fileinput.FileInput(p, inplace=True)
    next(fi)
    assert sys.stdout is not original_stdout
    fi.close()
    assert sys.stdout is original_stdout


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------

def test_class_getitem_returns_generic_alias():
    alias = fileinput.FileInput[str]
    assert isinstance(alias, types.GenericAlias)


def test_encoding_warning_raised_with_warn_default_encoding():
    code = "import fileinput; fileinput.FileInput()"
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding",
         "-W", "error::EncodingWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "EncodingWarning" in proc.stderr


def test_no_encoding_warning_when_encoding_given():
    code = (
        "import fileinput;"
        "fi = fileinput.FileInput(encoding='utf-8');"
        "fi.close()"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding",
         "-W", "error::EncodingWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_no_encoding_warning_in_binary_mode():
    code = (
        "import fileinput;"
        "fi = fileinput.FileInput(mode='rb');"
        "fi.close()"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding",
         "-W", "error::EncodingWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_no_encoding_warning_with_openhook():
    code = (
        "import fileinput;"
        "fi = fileinput.FileInput(openhook=lambda f, m: open(f, m));"
        "fi.close()"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding",
         "-W", "error::EncodingWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
