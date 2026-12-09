"""Comprehensive, deterministic pytest suite for the stdlib ``fileinput`` module.

The suite always imports the *real installed* ``fileinput`` package; it never
imports the read-only local copy (``target_source_readonly.py``).
"""

import bz2
import gzip
import io
import os
import subprocess
import sys
import types

import pytest

import fileinput

pytestmark = pytest.mark.filterwarnings("ignore::EncodingWarning")


# --------------------------------------------------------------------------- #
# helpers / fixtures
# --------------------------------------------------------------------------- #

def write(path, text, encoding="utf-8"):
    """Create a text file with an explicit newline policy and return its path."""
    path = os.fspath(path)
    with open(path, "w", encoding=encoding, newline="") as fh:
        fh.write(text)
    return path


@pytest.fixture(autouse=True)
def _isolate_fileinput_state():
    """Reset module globals and process-wide stdio/argv around every test."""
    saved_stdin = sys.stdin
    saved_stdout = sys.stdout
    saved_argv = sys.argv
    fileinput.close()
    try:
        yield
    finally:
        fileinput.close()
        sys.stdin = saved_stdin
        sys.stdout = saved_stdout
        sys.argv = saved_argv


# --------------------------------------------------------------------------- #
# module surface
# --------------------------------------------------------------------------- #

def test_all_exports():
    assert set(fileinput.__all__) == {
        "input", "close", "nextfile", "filename", "lineno", "filelineno",
        "fileno", "isfirstline", "isstdin", "FileInput", "hook_compressed",
        "hook_encoded",
    }


@pytest.mark.parametrize(
    "func",
    ["nextfile", "filename", "lineno", "filelineno", "fileno",
     "isfirstline", "isstdin"],
)
def test_module_functions_require_active_input(func):
    assert fileinput._state is None
    with pytest.raises(RuntimeError, match="no active input"):
        getattr(fileinput, func)()


def test_close_without_active_input_is_noop():
    fileinput.close()
    assert fileinput._state is None


def test_input_sets_state_and_returns_fileinput(tmp_path):
    a = write(tmp_path / "a.txt", "l1\nl2\n")
    it = fileinput.input([a], encoding="utf-8")
    assert isinstance(it, fileinput.FileInput)
    assert fileinput._state is it
    assert it.readline() == "l1\n"


def test_input_twice_while_active_raises(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    next(it)  # opening is lazy: this is what populates FileInput._file
    with pytest.raises(RuntimeError, match=r"input\(\) already active"):
        fileinput.input([a], encoding="utf-8")


def test_input_before_first_read_may_be_reinitialised(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    first = fileinput.input([a], encoding="utf-8")
    assert first._file is None
    second = fileinput.input([a], encoding="utf-8")
    assert fileinput._state is second


def test_input_after_exhaustion_is_allowed(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    assert list(it) == ["x\n"]
    assert it._file is None
    again = fileinput.input([a], encoding="utf-8")
    assert fileinput._state is again


def test_module_functions_after_close_raise(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    fileinput.input([a], encoding="utf-8")
    fileinput.close()
    assert fileinput._state is None
    with pytest.raises(RuntimeError, match="no active input"):
        fileinput.filename()


# --------------------------------------------------------------------------- #
# module-level proxy functions
# --------------------------------------------------------------------------- #

def test_module_wrappers_track_current_line(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\nb2\n")
    it = fileinput.input([a, b], encoding="utf-8")

    # nothing read yet
    assert fileinput.filename() is None
    assert fileinput.lineno() == 0
    assert fileinput.filelineno() == 0
    assert fileinput.isfirstline() is False
    assert fileinput.isstdin() is False
    assert fileinput.fileno() == -1

    assert next(it) == "a1\n"
    assert fileinput.filename() == a
    assert fileinput.lineno() == 1
    assert fileinput.filelineno() == 1
    assert fileinput.isfirstline() is True
    assert fileinput.fileno() == it.fileno()
    assert fileinput.fileno() >= 0

    assert next(it) == "a2\n"
    assert fileinput.lineno() == 2
    assert fileinput.filelineno() == 2
    assert fileinput.isfirstline() is False

    assert next(it) == "a3\n"
    assert fileinput.lineno() == 3
    assert fileinput.filelineno() == 3

    assert next(it) == "b1\n"
    assert fileinput.filename() == b
    assert fileinput.lineno() == 4
    assert fileinput.filelineno() == 1
    assert fileinput.isfirstline() is True


def test_module_nextfile_skips_rest_of_file(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\n")
    it = fileinput.input([a, b], encoding="utf-8")
    assert next(it) == "a1\n"
    fileinput.nextfile()
    assert next(it) == "b1\n"
    assert fileinput.filename() == b
    assert fileinput.lineno() == 2       # a1 + b1
    assert fileinput.filelineno() == 1


def test_module_close_stops_iteration(tmp_path):
    a = write(tmp_path / "a.txt", "x\ny\n")
    it = fileinput.input([a], encoding="utf-8")
    assert next(it) == "x\n"
    fileinput.close()
    assert fileinput._state is None
    assert it._files == ()
    with pytest.raises(StopIteration):
        next(it)


# --------------------------------------------------------------------------- #
# FileInput construction
# --------------------------------------------------------------------------- #

def test_constructor_defaults_to_argv_tail(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    sys.argv = ["prog", a]
    it = fileinput.FileInput(encoding="utf-8")
    assert next(it) == "x\n"
    assert it.filename() == a


def test_constructor_none_files_with_empty_argv_uses_stdin():
    sys.argv = ["prog"]
    it = fileinput.FileInput(encoding="utf-8")
    assert it._files == ("-",)


def test_constructor_empty_sequence_uses_stdin():
    it = fileinput.FileInput([], encoding="utf-8")
    assert it._files == ("-",)


def test_constructor_string_is_single_file(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.FileInput(a, encoding="utf-8")
    assert it._files == (a,)


def test_constructor_pathlike(tmp_path):
    p = tmp_path / "a.txt"
    write(p, "x\n")
    it = fileinput.FileInput(p, encoding="utf-8")
    assert it._files == (os.fspath(p),)


def test_constructor_accepts_iterable(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    b = write(tmp_path / "b.txt", "y\n")
    it = fileinput.FileInput(iter([a, b]), encoding="utf-8")
    assert it._files == (a, b)


def test_constructor_initial_state_is_empty(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.FileInput(a, encoding="utf-8")
    assert it.filename() is None
    assert it.lineno() == 0
    assert it.filelineno() == 0
    assert it.isfirstline() is False
    assert it.isstdin() is False
    assert it.fileno() == -1


@pytest.mark.parametrize("bad_mode", ["w", "a", "r+", "rb+", ""])
def test_constructor_rejects_non_read_modes(bad_mode):
    with pytest.raises(ValueError, match=r"must be 'r' or 'rb'"):
        fileinput.FileInput("x", mode=bad_mode)


def test_constructor_mode_bookkeeping():
    it_r = fileinput.FileInput("x", mode="r")
    assert it_r._mode == "r"
    assert it_r._write_mode == "w"
    it_rb = fileinput.FileInput("x", mode="rb")
    assert it_rb._mode == "rb"
    assert it_rb._write_mode == "wb"


def test_constructor_openhook_must_be_callable():
    with pytest.raises(ValueError, match="openhook must be callable"):
        fileinput.FileInput("x", openhook=42)


def test_constructor_openhook_plus_inplace_rejected():
    with pytest.raises(ValueError,
                       match="cannot use an opening hook in inplace mode"):
        fileinput.FileInput("x", inplace=True,
                            openhook=fileinput.hook_compressed)
    # inplace check wins over the callable check
    with pytest.raises(ValueError,
                       match="cannot use an opening hook in inplace mode"):
        fileinput.FileInput("x", inplace=True, openhook=42)


def test_constructor_accepts_callable_openhook(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.FileInput(a, openhook=lambda fn, mode: open(fn, mode))
    assert it._openhook is not None
    assert next(it) == "x\n"


# --------------------------------------------------------------------------- #
# iteration and line-number bookkeeping
# --------------------------------------------------------------------------- #

def test_iteration_cumulative_and_per_file_numbers(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\nb2\n")
    it = fileinput.input([a, b], encoding="utf-8")
    expected = [
        (a, 1, 1, True, "a1\n"),
        (a, 2, 2, False, "a2\n"),
        (a, 3, 3, False, "a3\n"),
        (b, 4, 1, True, "b1\n"),
        (b, 5, 2, False, "b2\n"),
    ]
    seen = []
    for line in it:
        seen.append((it.filename(), it.lineno(), it.filelineno(),
                     it.isfirstline(), line))
    assert seen == expected
    # state persists describing the last line read
    assert it.filename() == b
    assert it.lineno() == 5
    assert it.filelineno() == 2
    assert it.isfirstline() is False


def test_last_line_without_trailing_newline(tmp_path):
    a = write(tmp_path / "a.txt", "x\ny")
    it = fileinput.input([a], encoding="utf-8")
    assert list(it) == ["x\n", "y"]


def test_empty_files_skipped_and_last_empty_reported(tmp_path):
    a = write(tmp_path / "empty.txt", "")
    b = write(tmp_path / "b.txt", "b1\n")
    it = fileinput.input([a, b], encoding="utf-8")
    assert list(it) == ["b1\n"]
    assert it.filename() == b

    c = write(tmp_path / "empty2.txt", "")
    it2 = fileinput.input([c], encoding="utf-8")
    assert list(it2) == []
    assert it2.filename() == c          # only noticeable when the last file is empty
    assert it2.lineno() == 0


def test_readline_method_usable_directly(tmp_path):
    a = write(tmp_path / "a.txt", "x\ny\n")
    b = write(tmp_path / "b.txt", "z\n")
    it = fileinput.input([a, b], encoding="utf-8")
    assert it.readline() == "x\n"
    assert it.readline() == "y\n"
    assert it.readline() == "z\n"
    assert it.readline() == ""
    assert it.readline() == ""          # stable once exhausted


def test_second_iteration_yields_nothing(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    assert list(it) == ["x\n"]
    assert list(it) == []


def test_nextfile_skips_remainder_and_defers_filename(tmp_path):
    a = write(tmp_path / "a.txt", "a1\na2\na3\n")
    b = write(tmp_path / "b.txt", "b1\nb2\n")
    it = fileinput.input([a, b], encoding="utf-8")
    assert next(it) == "a1\n"
    it.nextfile()
    # filename/line numbers unchanged until the next line is read
    assert it.filename() == a
    assert it.lineno() == 1
    assert it.filelineno() == 1
    assert next(it) == "b1\n"
    assert it.filename() == b
    assert it.lineno() == 2
    assert it.filelineno() == 1


def test_nextfile_before_any_read_has_no_effect(tmp_path):
    a = write(tmp_path / "a.txt", "a1\n")
    it = fileinput.input([a], encoding="utf-8")
    it.nextfile()                        # cannot skip the first file
    assert it._files == (a,)
    assert next(it) == "a1\n"


def test_nextfile_after_exhaustion_has_no_effect(tmp_path):
    a = write(tmp_path / "a.txt", "a1\n")
    it = fileinput.input([a], encoding="utf-8")
    assert list(it) == ["a1\n"]
    it.nextfile()
    assert it.filename() == a
    assert next(it, "END") == "END"


def test_fileno_lifecycle(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    assert it.fileno() == -1             # no file open yet
    next(it)
    assert it.fileno() >= 0
    list(it)
    assert it.fileno() == -1             # closed after exhaustion


def test_fileno_minus_one_for_opaque_stream(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], openhook=lambda fn, mode: io.StringIO("h\n"))
    assert next(it) == "h\n"
    assert it.fileno() == -1


def test_context_manager_closes_sequence(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    with fileinput.input([a], encoding="utf-8") as it:
        assert it is fileinput._state
        assert next(it) == "x\n"
    assert it._files == ()
    with pytest.raises(StopIteration):
        next(it)


def test_close_is_idempotent(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    next(it)
    it.close()
    it.close()
    assert it._files == ()
    with pytest.raises(StopIteration):
        next(it)


def test_readline_after_close_returns_empties(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.FileInput(a, encoding="utf-8")
    it.close()
    assert it.readline() == ""

    itb = fileinput.FileInput(a, mode="rb")
    itb.close()
    assert itb.readline() == b""


def test_missing_file_raises_oserror(tmp_path):
    missing = str(tmp_path / "nope.txt")
    it = fileinput.input([missing], encoding="utf-8")
    with pytest.raises(OSError):
        next(it)


# --------------------------------------------------------------------------- #
# stdio handling
# --------------------------------------------------------------------------- #

def test_dash_filename_reads_stdin(tmp_path):
    sys.stdin = io.StringIO("s1\ns2\n")
    it = fileinput.input(["-"], encoding="utf-8")
    assert next(it) == "s1\n"
    assert it.filename() == "<stdin>"
    assert it.isstdin() is True
    assert it.fileno() == -1
    assert list(it) == ["s2\n"]
    assert not sys.stdin.closed           # stdin must not be closed by us


def test_binary_stdin_reads_buffer():
    class FakeStdin:
        buffer = io.BytesIO(b"b1\nb2\n")

    sys.stdin = FakeStdin()
    it = fileinput.input(["-"], mode="rb")
    assert next(it) == b"b1\n"
    assert it.isstdin() is True
    assert list(it) == [b"b2\n"]


def test_stdin_reused_yields_nothing_second_time():
    sys.stdin = io.StringIO("only\n")
    it = fileinput.input(["-", "-"], encoding="utf-8")
    assert list(it) == ["only\n"]


def test_non_stdin_lines_report_isstdin_false(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    next(it)
    assert it.isstdin() is False


# --------------------------------------------------------------------------- #
# binary mode and encodings
# --------------------------------------------------------------------------- #

def test_binary_mode_over_file(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"ab\ncd\n")
    it = fileinput.input([str(p)], mode="rb")
    assert list(it) == [b"ab\n", b"cd\n"]
    assert it.filename() == str(p)


def test_encoding_parameter(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("h\u00e9llo\n".encode("latin-1"))
    it = fileinput.input([str(p)], encoding="latin-1")
    assert next(it) == "h\u00e9llo\n"
    assert it._encoding == "latin-1"


def test_errors_parameter_replaces_undecodable_bytes(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"ok\n\xff\xfe\n")
    it = fileinput.input([str(p)], encoding="utf-8", errors="replace")
    lines = list(it)
    assert lines[0] == "ok\n"
    assert lines[1].endswith("\n")
    assert "\ufffd" in lines[1]          # undecodable byte replaced


def test_default_encoding_warning_emitted_in_subprocess(tmp_path):
    code = (
        "import warnings, fileinput\n"
        "warnings.simplefilter('error')\n"
        "try:\n"
        "    fileinput.input([])\n"
        "except Warning as w:\n"
        "    print('RAISED:' + type(w).__name__)\n"
        "else:\n"
        "    print('NO-WARNING')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RAISED:EncodingWarning" in proc.stdout


def test_explicit_encoding_suppresses_default_encoding_warning(tmp_path):
    code = (
        "import warnings, fileinput\n"
        "warnings.simplefilter('error')\n"
        "try:\n"
        "    fileinput.input([], encoding='utf-8')\n"
        "except Warning as w:\n"
        "    print('RAISED:' + type(w).__name__)\n"
        "else:\n"
        "    print('CLEAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-c", code],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN" in proc.stdout


# --------------------------------------------------------------------------- #
# in-place filtering
# --------------------------------------------------------------------------- #

def test_inplace_rewrites_and_drops_default_backup(tmp_path):
    a = write(tmp_path / "a.txt", "one\ntwo\n")
    it = fileinput.input([a], inplace=True)
    for line in it:
        sys.stdout.write(line.upper())
    with open(a, encoding="utf-8") as fh:
        assert fh.read() == "ONE\nTWO\n"
    assert not os.path.exists(a + ".bak")


def test_inplace_keeps_named_backup(tmp_path):
    a = write(tmp_path / "a.txt", "one\ntwo\n")
    it = fileinput.input([a], inplace=True, backup=".orig")
    for line in it:
        sys.stdout.write(line.replace("o", "0"))
    with open(a, encoding="utf-8") as fh:
        assert fh.read() == "0ne\ntw0\n"
    assert os.path.exists(a + ".orig")
    with open(a + ".orig", encoding="utf-8") as fh:
        assert fh.read() == "one\ntwo\n"


def test_inplace_restores_stdout(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    orig = sys.stdout
    it = fileinput.input([a], inplace=True)
    assert list(it) == ["x\n"]           # stdout is redirected while iterating
    assert sys.stdout is orig
    assert it._output is None


def test_inplace_over_multiple_files(tmp_path):
    a = write(tmp_path / "a.txt", "a1\n")
    b = write(tmp_path / "b.txt", "b1\n")
    orig = sys.stdout
    it = fileinput.input([a, b], inplace=True)
    for line in it:
        sys.stdout.write(line.strip() + "!\n")
    with open(a, encoding="utf-8") as fh:
        assert fh.read() == "a1!\n"
    with open(b, encoding="utf-8") as fh:
        assert fh.read() == "b1!\n"
    assert sys.stdout is orig            # stdout restored after the run
    assert not os.path.exists(a + ".bak")
    assert not os.path.exists(b + ".bak")


# --------------------------------------------------------------------------- #
# hooks
# --------------------------------------------------------------------------- #

def test_hook_compressed_plain_file(tmp_path):
    a = write(tmp_path / "a.txt", "p1\np2\n")
    it = fileinput.input([a], openhook=fileinput.hook_compressed,
                         encoding="utf-8")
    assert list(it) == ["p1\n", "p2\n"]


def test_hook_compressed_gzip_text(tmp_path):
    p = tmp_path / "a.txt.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write("g1\ng2\n")
    it = fileinput.input([str(p)], openhook=fileinput.hook_compressed,
                         encoding="utf-8")
    assert list(it) == ["g1\n", "g2\n"]


def test_hook_compressed_bz2_text(tmp_path):
    p = tmp_path / "a.txt.bz2"
    with bz2.open(p, "wt", encoding="utf-8") as fh:
        fh.write("z1\nz2\n")
    it = fileinput.input([str(p)], openhook=fileinput.hook_compressed,
                         encoding="utf-8")
    assert list(it) == ["z1\n", "z2\n"]


def test_hook_compressed_gzip_binary(tmp_path):
    p = tmp_path / "a.bin.gz"
    with gzip.open(p, "wb") as fh:
        fh.write(b"G1\n")
    it = fileinput.input([str(p)], mode="rb",
                         openhook=fileinput.hook_compressed)
    assert list(it) == [b"G1\n"]


def test_hook_encoded_factory(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("\u00fcn\u00ef\n".encode("utf-16"))
    hook = fileinput.hook_encoded("utf-16")
    assert callable(hook)
    it = fileinput.input([str(p)], openhook=hook)
    assert list(it) == ["\u00fcn\u00ef\n"]


def test_hook_encoded_errors_argument(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"\xff\n")
    hook = fileinput.hook_encoded("ascii", errors="replace")
    it = fileinput.input([str(p)], openhook=hook)
    line = it.readline()
    assert line.endswith("\n")


# --------------------------------------------------------------------------- #
# misc dunder behaviour
# --------------------------------------------------------------------------- #

def test_generic_alias_via_class_getitem():
    alias = fileinput.FileInput[str]
    assert isinstance(alias, types.GenericAlias)
    assert alias.__origin__ is fileinput.FileInput


def test_fileinput_is_iterator():
    it = fileinput.FileInput([], encoding="utf-8")
    assert iter(it) is it


def test_backupfilename_reset_after_close(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], inplace=True)
    list(it)
    assert it._backupfilename is None
    assert it._savestdout is None


# --------------------------------------------------------------------------- #
# refinement pass: lifecycle, keyword-only args, error propagation
# --------------------------------------------------------------------------- #

@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnraisableExceptionWarning")
def test_mode_and_encoding_are_keyword_only():
    # A TypeError from keyword-only binding leaves a half-initialised object,
    # whose __del__ raises AttributeError; that is expected and suppressed.
    with pytest.raises(TypeError):
        fileinput.FileInput("x", False, "", "r")
    with pytest.raises(TypeError):
        fileinput.input("x", False, "", "r")


def test_input_accepts_pathlike(tmp_path):
    p = tmp_path / "a.txt"
    write(p, "x\n")
    it = fileinput.input(p, encoding="utf-8")
    assert next(it) == "x\n"
    assert it.filename() == os.fspath(p)


def test_input_positional_inplace_and_backup(tmp_path):
    a = write(tmp_path / "a.txt", "d1\nd2\n")
    it = fileinput.input([a], True, ".keep")
    assert it._inplace is True
    assert it._backup == ".keep"
    for line in it:
        sys.stdout.write(line.replace("d", "D"))
    with open(a, encoding="utf-8") as fh:
        assert fh.read() == "D1\nD2\n"
    assert os.path.exists(a + ".keep")
    with open(a + ".keep", encoding="utf-8") as fh:
        assert fh.read() == "d1\nd2\n"


def test_inplace_filename_is_original_path(tmp_path):
    a = write(tmp_path / "a.txt", "x\ny\n")
    it = fileinput.input([a], inplace=True)
    assert next(it) == "x\n"
    assert it.filename() == a
    assert it.filelineno() == 1
    assert it.isfirstline() is True


def test_openhook_handle_is_closed_on_nextfile(tmp_path):
    a = write(tmp_path / "a.txt", "x\ny\n")
    b = write(tmp_path / "b.txt", "z\n")
    opened = []

    def hook(filename, mode):
        fh = open(filename, mode)
        opened.append(fh)
        return fh

    it = fileinput.input([a, b], openhook=hook)
    assert next(it) == "x\n"
    it.nextfile()
    assert opened[0].closed
    assert next(it) == "z\n"
    assert it.filename() == b


def test_openhook_exception_propagates(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")

    def hook(filename, mode):
        raise RuntimeError("kaboom")

    it = fileinput.input([a], openhook=hook)
    with pytest.raises(RuntimeError, match="kaboom"):
        next(it)


def test_opening_directory_raises_oserror(tmp_path):
    it = fileinput.input([str(tmp_path)], encoding="utf-8")
    with pytest.raises(OSError):
        next(it)


def test_stdin_is_not_closed_by_close():
    sys.stdin = io.StringIO("s\n")
    it = fileinput.input(["-"], encoding="utf-8")
    next(it)
    fileinput.close()
    assert not sys.stdin.closed
    assert it._isstdin is False


def test_isstdin_false_after_switching_to_regular_file(tmp_path):
    a = write(tmp_path / "a.txt", "f1\n")
    sys.stdin = io.StringIO("s1\n")
    it = fileinput.input(["-", a], encoding="utf-8")
    assert next(it) == "s1\n"
    assert it.isstdin() is True
    assert it.filename() == "<stdin>"
    assert next(it) == "f1\n"
    assert it.isstdin() is False
    assert it.filename() == a


def test_lineno_invariant_across_skipped_file(tmp_path):
    a = write(tmp_path / "a.txt", "1\n2\n3\n4\n")
    b = write(tmp_path / "b.txt", "5\n")
    it = fileinput.input([a, b], encoding="utf-8")
    assert next(it) == "1\n"
    assert next(it) == "2\n"
    it.nextfile()
    # still describes the last line read from the previous file
    assert it.lineno() == 2
    assert it.filename() == a
    assert next(it) == "5\n"
    assert it.lineno() == 3            # 2 read + this one
    assert it.filename() == b
    assert it.filelineno() == 1


def test_close_closes_underlying_handle(tmp_path):
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.input([a], encoding="utf-8")
    next(it)
    handle = it._file
    fileinput.close()
    assert handle.closed


def test_del_closes_file(tmp_path):
    import gc
    a = write(tmp_path / "a.txt", "x\n")
    it = fileinput.FileInput(a, encoding="utf-8")   # not tracked by module _state
    next(it)
    handle = it._file
    del it
    gc.collect()
    assert handle.closed


def test_hook_encoded_reusable_factory(tmp_path):
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_bytes("\u00e9\n".encode("utf-16"))
    p2.write_bytes("\u00e8\n".encode("utf-16"))
    hook = fileinput.hook_encoded("utf-16")
    it = fileinput.input([str(p1), str(p2)], openhook=hook)
    assert list(it) == ["\u00e9\n", "\u00e8\n"]


def test_mixed_known_and_unknown_hook_extensions(tmp_path):
    plain = write(tmp_path / "a.txt", "plain\n")
    gz = tmp_path / "b.txt.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write("zipped\n")
    it = fileinput.input([plain, str(gz)],
                         openhook=fileinput.hook_compressed,
                         encoding="utf-8")
    assert list(it) == ["plain\n", "zipped\n"]
