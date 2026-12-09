"""Deterministic pytest suite for the stdlib `fileinput` module."""

import io
import os
import sys
import gzip
import bz2
from pathlib import Path

import pytest

import fileinput
from fileinput import (
    FileInput,
    input as fi_input,
    close as fi_close,
    nextfile as fi_nextfile,
    filename as fi_filename,
    lineno as fi_lineno,
    filelineno as fi_filelineno,
    fileno as fi_fileno,
    isfirstline as fi_isfirstline,
    isstdin as fi_isstdin,
    hook_compressed,
    hook_encoded,
)


@pytest.fixture(autouse=True)
def _clean_state():
    fileinput.close()
    yield
    fileinput.close()


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_all_exports():
    expected = {
        "input", "close", "nextfile", "filename", "lineno", "filelineno",
        "fileno", "isfirstline", "isstdin", "FileInput", "hook_compressed",
        "hook_encoded",
    }
    assert set(fileinput.__all__) == expected


def test_class_getitem_generic_alias():
    alias = FileInput[str]
    assert getattr(alias, "__origin__", None) is FileInput


@pytest.mark.parametrize("func", [
    fi_nextfile, fi_filename, fi_lineno, fi_filelineno,
    fi_fileno, fi_isfirstline, fi_isstdin,
])
def test_module_funcs_require_active_input(func):
    with pytest.raises(RuntimeError, match="no active input"):
        func()


def test_close_without_state_is_noop():
    assert fileinput._state is None
    assert fileinput.close() is None
    assert fileinput._state is None


def test_input_already_active(tmp_path):
    f1 = _write(tmp_path / "a.txt", "one\n")
    f2 = _write(tmp_path / "b.txt", "two\n")
    it = fi_input([f1])
    next(it)  # opens _file, activating the global state
    with pytest.raises(RuntimeError, match="already active"):
        fi_input([f2])
    fileinput.close()


def test_input_before_any_read_can_be_replaced(tmp_path):
    f1 = _write(tmp_path / "a.txt", "one\n")
    fi_input([f1])
    assert fileinput._state._file is None  # not yet active
    fileinput.close()


def test_input_returns_fileinput_instance(tmp_path):
    f = _write(tmp_path / "a.txt", "x\n")
    obj = fi_input([f])
    assert isinstance(obj, FileInput)
    fileinput.close()


def test_str_filename_becomes_single_file(tmp_path):
    f = _write(tmp_path / "a.txt", "hello\n")
    obj = FileInput(f)
    assert obj._files == (f,)


def test_pathlike_filename(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("hi\n", encoding="utf-8")
    obj = FileInput(p)
    assert obj._files == (os.fspath(p),)


def test_none_files_uses_argv(tmp_path, monkeypatch):
    f = _write(tmp_path / "a.txt", "argv-line\n")
    monkeypatch.setattr(sys, "argv", ["prog", f])
    obj = FileInput(None)
    assert obj._files == (f,)


def test_empty_files_defaults_to_stdin():
    obj = FileInput([])
    assert obj._files == ("-",)


def test_list_files_coerced_to_tuple(tmp_path):
    f = _write(tmp_path / "a.txt", "l\n")
    obj = FileInput([f, f])
    assert obj._files == (f, f)


@pytest.mark.parametrize("mode", ["w", "a", "r+", "wb", "rw", ""])
def test_invalid_mode_raises(mode):
    with pytest.raises(ValueError, match="must be 'r' or 'rb'"):
        FileInput([], mode=mode)


@pytest.mark.parametrize("mode", ["r", "rb"])
def test_valid_modes(mode):
    obj = FileInput([], mode=mode)
    assert obj._mode == mode
    assert obj._write_mode == mode.replace("r", "w")


def test_openhook_non_callable_raises():
    with pytest.raises(ValueError, match="must be callable"):
        FileInput([], openhook=42)


def test_openhook_with_inplace_raises():
    with pytest.raises(ValueError, match="cannot use an opening hook in inplace"):
        FileInput([], inplace=True, openhook=lambda *a, **k: None)


def test_iterate_single_file(tmp_path):
    f = _write(tmp_path / "a.txt", "one\ntwo\nthree\n")
    lines = [line for line in fi_input([f])]
    assert lines == ["one\n", "two\n", "three\n"]
    assert fi_lineno() == 3
    assert fi_filelineno() == 3
    assert fi_filename() == f
    assert fi_isfirstline() is False
    assert fi_isstdin() is False


def test_initial_values_before_reading(tmp_path):
    f = _write(tmp_path / "a.txt", "only\n")
    obj = FileInput([f])
    assert obj.filename() is None
    assert obj.lineno() == 0
    assert obj.filelineno() == 0
    assert obj.isfirstline() is False
    assert obj.isstdin() is False
    assert obj.fileno() == -1


def test_first_line_flags(tmp_path):
    f = _write(tmp_path / "a.txt", "first\nsecond\n")
    it = fi_input([f])
    assert next(it) == "first\n"
    assert fi_isfirstline() is True
    assert fi_filelineno() == 1
    assert fi_lineno() == 1
    next(it)
    assert fi_isfirstline() is False


def test_no_trailing_newline_last_line(tmp_path):
    f = _write(tmp_path / "a.txt", "one\ntwo")
    assert [l for l in fi_input([f])] == ["one\n", "two"]


def test_multiple_files_cumulative_lineno(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\na2\n")
    b = _write(tmp_path / "b.txt", "b1\nb2\nb3\n")
    seen = []
    for line in fi_input([a, b]):
        seen.append((fi_filename(), fi_lineno(), fi_filelineno(),
                     fi_isfirstline()))
    assert seen == [
        (a, 1, 1, True),
        (a, 2, 2, False),
        (b, 3, 1, True),
        (b, 4, 2, False),
        (b, 5, 3, False),
    ]
    assert fi_lineno() == 5
    assert fi_filelineno() == 3
    assert fi_filename() == b


def test_readline_method_matches_iteration(tmp_path):
    f = _write(tmp_path / "a.txt", "x\ny\nz\n")
    obj = FileInput([f])
    assert obj.readline() == "x\n"
    assert obj.readline() == "y\n"
    assert obj.readline() == "z\n"
    assert obj.readline() == ""


def test_next_via_builtin(tmp_path):
    f = _write(tmp_path / "a.txt", "p\nq\n")
    it = iter(fi_input([f]))
    assert next(it) == "p\n"
    assert next(it) == "q\n"
    with pytest.raises(StopIteration):
        next(it)


def test_empty_file_then_nonempty(tmp_path):
    empty = _write(tmp_path / "empty.txt", "")
    data = _write(tmp_path / "data.txt", "hello\n")
    lines = list(fi_input([empty, data]))
    assert lines == ["hello\n"]
    assert fi_filename() == data


def test_trailing_empty_file_is_noticeable(tmp_path):
    data = _write(tmp_path / "data.txt", "hello\n")
    empty = _write(tmp_path / "empty.txt", "")
    lines = list(fi_input([data, empty]))
    assert lines == ["hello\n"]
    # The trailing empty file is opened, so filename() reflects it.
    assert fi_filename() == empty
    assert fi_filelineno() == 0


def test_all_empty_files(tmp_path):
    e1 = _write(tmp_path / "e1.txt", "")
    e2 = _write(tmp_path / "e2.txt", "")
    assert list(fi_input([e1, e2])) == []


def test_nextfile_skips_rest_of_current_file(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = _write(tmp_path / "b.txt", "b1\n")
    it = fi_input([a, b])
    assert next(it) == "a1\n"
    fi_nextfile()
    assert next(it) == "b1\n"
    assert fi_filename() == b
    assert fi_lineno() == 2


def test_nextfile_method_skips(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\na2\n")
    b = _write(tmp_path / "b.txt", "b1\n")
    obj = FileInput([a, b])
    assert obj.readline() == "a1\n"
    obj.nextfile()
    assert obj.readline() == "b1\n"
    assert obj.filename() == b
    assert obj.lineno() == 2


def test_module_nextfile_before_first_line_has_no_effect(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\n")
    it = fi_input([a])
    fi_nextfile()
    assert next(it) == "a1\n"


def test_module_nextfile_after_end_has_no_effect(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\n")
    it = fi_input([a])
    next(it)
    with pytest.raises(StopIteration):
        next(it)
    fi_nextfile()
    assert fi_filename() == a


def test_filename_unchanged_until_next_file_first_line(tmp_path):
    a = _write(tmp_path / "a.txt", "a1\n")
    b = _write(tmp_path / "b.txt", "b1\n")
    it = fi_input([a, b])
    next(it)
    fi_nextfile()
    # filename is only updated once the first line of the next file is read
    assert fi_filename() == a
    assert next(it) == "b1\n"
    assert fi_filename() == b


def test_module_close_resets_state(tmp_path):
    f = _write(tmp_path / "a.txt", "a\n")
    fi_input([f])
    assert fileinput._state is not None
    fi_close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError):
        fi_lineno()


def test_close_is_idempotent(tmp_path):
    f = _write(tmp_path / "a.txt", "a\n")
    obj = FileInput([f])
    obj.close()
    obj.close()
    assert obj._files == ()


def test_context_manager_closes(tmp_path):
    f = _write(tmp_path / "a.txt", "a\nb\n")
    with FileInput([f]) as obj:
        assert next(obj) == "a\n"
    assert obj._files == ()


def test_context_manager_enter_returns_self(tmp_path):
    f = _write(tmp_path / "a.txt", "a\n")
    obj = FileInput([f])
    assert obj.__enter__() is obj
    obj.close()


def test_fileno_with_regular_file(tmp_path):
    f = _write(tmp_path / "a.txt", "a\n")
    it = fi_input([f])
    next(it)
    assert fi_fileno() == it._file.fileno()
    assert fi_fileno() >= 0


def test_fileno_before_reading(tmp_path):
    obj = FileInput([_write(tmp_path / "a.txt", "a\n")])
    assert obj.fileno() == -1


def test_stdin_dash(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("s1\ns2\n"))
    seen = [(line, fi_isstdin(), fi_filename()) for line in fi_input(["-"])]
    assert seen == [("s1\n", True, "<stdin>"), ("s2\n", True, "<stdin>")]


def test_stdin_default_when_no_files(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("only\n"))
    seen = [(line, fi_isstdin()) for line in fi_input([])]
    assert seen == [("only\n", True)]
    # After the sequence is exhausted, stdin flag is reset.
    assert fi_isstdin() is False


def test_stdin_fileno_returns_minus_one(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x\n"))
    it = fi_input(["-"])
    next(it)
    assert fi_fileno() == -1


def test_stdin_not_closed(monkeypatch):
    fake = io.StringIO("x\n")
    monkeypatch.setattr(sys, "stdin", fake)
    list(fi_input(["-"]))
    assert not fake.closed


def test_stdin_twice_second_empty(monkeypatch):
    fake = io.StringIO("once\n")
    monkeypatch.setattr(sys, "stdin", fake)
    lines = list(fi_input(["-", "-"]))
    assert lines == ["once\n"]


def test_binary_mode_lines(tmp_path):
    f = tmp_path / "b.bin"
    f.write_bytes(b"ab\ncd\n")
    lines = list(fi_input([str(f)], mode="rb"))
    assert lines == [b"ab\n", b"cd\n"]


def test_binary_mode_empty_returns_bytes():
    obj = FileInput([], mode="rb")
    obj._files = ()
    assert obj._readline() == b""


def test_text_mode_empty_returns_str():
    obj = FileInput([])
    obj._files = ()
    assert obj._readline() == ""


def test_binary_stdin(monkeypatch):
    fake = io.BytesIO(b"b1\nb2\n")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(fake))
    it = fi_input(["-"], mode="rb")
    out = list(it)
    assert out == [b"b1\n", b"b2\n"]
    assert fi_isstdin() is True


def test_encoding_argument(tmp_path):
    f = tmp_path / "u.txt"
    f.write_bytes("h\u00e9llo\n".encode("latin-1"))
    lines = list(fi_input([str(f)], encoding="latin-1"))
    assert lines == ["h\u00e9llo\n"]


def test_errors_argument(tmp_path):
    f = tmp_path / "u.txt"
    f.write_bytes(b"ok\n\xff\n")
    lines = list(fi_input([str(f)], encoding="utf-8", errors="replace"))
    assert lines[0] == "ok\n"
    assert "\ufffd" in "".join(lines)


def test_missing_file_raises_oserror(tmp_path):
    missing = str(tmp_path / "nope.txt")
    with pytest.raises(OSError):
        list(fi_input([missing]))


def test_custom_openhook(tmp_path):
    f = _write(tmp_path / "a.txt", "hooked\n")
    calls = []

    def hook(name, mode):
        calls.append((name, mode))
        return open(name, mode)

    lines = list(fi_input([f], openhook=hook))
    assert lines == ["hooked\n"]
    assert calls == [(f, "r")]


def test_openhook_with_encoding(tmp_path):
    f = _write(tmp_path / "a.txt", "enc\n")
    captured = {}

    def hook(name, mode, encoding=None, errors=None):
        captured["encoding"] = encoding
        captured["errors"] = errors
        return open(name, mode, encoding=encoding, errors=errors)

    lines = list(fi_input([f], openhook=hook, encoding="utf-8"))
    assert lines == ["enc\n"]
    assert captured == {"encoding": "utf-8", "errors": None}


def test_inplace_rewrites_file(tmp_path, capsys):
    f = _write(tmp_path / "a.txt", "one\ntwo\n")
    with fi_input([f], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line.upper())
    out = capsys.readouterr().out
    assert out == "ONE\nTWO\n"
    assert Path(f).read_text(encoding="utf-8") == "ONE\nTWO\n"
    assert not os.path.exists(f + ".bak")


def test_inplace_with_backup_kept(tmp_path, capsys):
    f = _write(tmp_path / "a.txt", "abc\n")
    with fi_input([f], inplace=True, backup=".orig") as fi:
        for line in fi:
            sys.stdout.write(line.strip() + "!\n")
    capsys.readouterr()
    assert Path(f).read_text(encoding="utf-8") == "abc!\n"
    assert os.path.exists(f + ".orig")
    assert Path(f + ".orig").read_text(encoding="utf-8") == "abc\n"


def test_inplace_stdout_restored(tmp_path, capsys):
    f = _write(tmp_path / "a.txt", "z\n")
    original = sys.stdout
    with fi_input([f], inplace=True) as fi:
        list(fi)
    assert sys.stdout is original


def test_inplace_uses_original_permissions(tmp_path, capsys):
    f = _write(tmp_path / "a.txt", "perm\n")
    os.chmod(f, 0o640)
    with fi_input([f], inplace=True) as fi:
        for line in fi:
            sys.stdout.write(line)
    capsys.readouterr()
    mode = os.stat(f).st_mode & 0o777
    assert mode == 0o640


def test_inplace_dash_is_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("stdinline\n"))
    seen = []
    with fi_input(["-"], inplace=True) as fi:
        for line in fi:
            seen.append(line)
    assert seen == ["stdinline\n"]
    assert fi_isstdin() is True


def test_hook_compressed_gz(tmp_path):
    p = tmp_path / "data.txt.gz"
    with gzip.open(p, "wt", encoding="utf-8") as g:
        g.write("gzline\n")
    lines = list(fi_input([str(p)], openhook=hook_compressed))
    assert lines == ["gzline\n"]


def test_hook_compressed_bz2(tmp_path):
    p = tmp_path / "data.txt.bz2"
    with bz2.open(p, "wt", encoding="utf-8") as b:
        b.write("bzline\n")
    lines = list(fi_input([str(p)], openhook=hook_compressed))
    assert lines == ["bzline\n"]


def test_hook_compressed_plain(tmp_path):
    f = _write(tmp_path / "plain.txt", "plain\n")
    lines = list(fi_input([f], openhook=hook_compressed))
    assert lines == ["plain\n"]


def test_hook_compressed_binary_gz(tmp_path):
    p = tmp_path / "data.bin.gz"
    with gzip.open(p, "wb") as g:
        g.write(b"bytes\n")
    lines = list(fi_input([str(p)], mode="rb", openhook=hook_compressed))
    assert lines == [b"bytes\n"]


def test_hook_compressed_gz_underscore_ext(tmp_path):
    # ".gz" match requires exact extension via splitext
    p = tmp_path / "data.gzip"
    p.write_text("notgzip\n", encoding="utf-8")
    lines = list(fi_input([str(p)], openhook=hook_compressed))
    assert lines == ["notgzip\n"]


def test_hook_encoded_returns_callable(tmp_path):
    op = hook_encoded("utf-8")
    assert callable(op)
    f = tmp_path / "u.txt"
    f.write_bytes("h\u00e9llo\n".encode("utf-8"))
    lines = list(fi_input([str(f)], openhook=op))
    assert lines == ["h\u00e9llo\n"]


def test_hook_encoded_with_errors(tmp_path):
    f = tmp_path / "u.txt"
    f.write_bytes(b"a\xffb\n")
    op = hook_encoded("utf-8", errors="replace")
    lines = list(fi_input([str(f)], openhook=op))
    assert "\ufffd" in lines[0]


def test_del_closes(tmp_path):
    f = _write(tmp_path / "a.txt", "a\n")
    obj = FileInput([f])
    next(obj)
    obj.__del__()
    assert obj._files == ()
