import io
import os
import sys
import tokenize
import tempfile
import pytest

import tabnanny
from tabnanny import (
    check,
    NannyNag,
    process_tokens,
    Whitespace,
    format_witnesses,
    _process_tokens,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def tokens_from_source(source):
    """Generate tokens from a source string."""
    return tokenize.generate_tokens(io.StringIO(source).readline)


def run_process_tokens(source):
    return process_tokens(tokens_from_source(source))


# ---------------------------------------------------------------------------
# Whitespace tests
# ---------------------------------------------------------------------------

def test_whitespace_empty():
    ws = Whitespace("")
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.norm == ((), 0)
    assert ws.is_simple is True


def test_whitespace_spaces_only():
    ws = Whitespace("    ")
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.norm == ((), 4)
    assert ws.is_simple is True


def test_whitespace_tabs_only():
    ws = Whitespace("\t\t")
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.norm == ((2,), 0)
    assert ws.is_simple is True


def test_whitespace_mixed():
    ws = Whitespace(" \t ")
    assert ws.n == 3
    assert ws.nt == 1
    # one space, then tab (count[1] += 1), then trailing space
    assert ws.norm == ((0, 1), 1)
    assert ws.is_simple is False


def test_whitespace_stops_at_non_whitespace():
    ws = Whitespace("  x  ")
    assert ws.n == 2
    assert ws.nt == 0
    assert ws.norm == ((), 2)


def test_longest_run_of_spaces():
    assert Whitespace("").longest_run_of_spaces() == 0
    assert Whitespace("   ").longest_run_of_spaces() == 3
    assert Whitespace("\t").longest_run_of_spaces() == 0
    assert Whitespace(" \t ").longest_run_of_spaces() == 1


def test_indent_level_tabsize():
    ws = Whitespace("    ")
    assert ws.indent_level(4) == 4
    assert ws.indent_level(8) == 4
    assert ws.indent_level(2) == 4


def test_indent_level_tabs():
    ws = Whitespace("\t")
    assert ws.indent_level(8) == 8
    assert ws.indent_level(4) == 4
    assert ws.indent_level(1) == 1


def test_indent_level_mixed():
    ws = Whitespace(" \t")
    # one space then tab: count[1] = 1, nt = 1
    # indent_level(8): trailing=0, il = 1//8*1 = 0, + 8*1 = 8
    assert ws.indent_level(8) == 8
    assert ws.indent_level(4) == 4


def test_equal_same():
    a = Whitespace("    ")
    b = Whitespace("    ")
    assert a.equal(b)
    assert b.equal(a)


def test_equal_different():
    a = Whitespace("    ")
    b = Whitespace("\t")
    assert not a.equal(b)


def test_not_equal_witness():
    a = Whitespace("    ")
    b = Whitespace("\t")
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for ts, ai, bi in witness:
        assert ai != bi


def test_less_simple():
    a = Whitespace("  ")
    b = Whitespace("    ")
    assert a.less(b)
    assert not b.less(a)


def test_less_equal_returns_false():
    a = Whitespace("    ")
    b = Whitespace("    ")
    assert not a.less(b)


def test_less_tabs():
    a = Whitespace("\t")
    b = Whitespace("\t\t")
    assert a.less(b)
    assert not b.less(a)


def test_not_less_witness():
    a = Whitespace("    ")
    b = Whitespace("  ")
    witness = a.not_less_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for ts, ai, bi in witness:
        assert ai >= bi


# ---------------------------------------------------------------------------
# format_witnesses tests
# ---------------------------------------------------------------------------

def test_format_witnesses_single():
    result = format_witnesses([(8, 4, 8)])
    assert result == "at tab size 8"


def test_format_witnesses_multiple():
    result = format_witnesses([(4, 4, 8), (8, 8, 16)])
    assert result == "at tab sizes 4, 8"


# ---------------------------------------------------------------------------
# NannyNag tests
# ---------------------------------------------------------------------------

def test_nanny_nag_attributes():
    nag = NannyNag(5, "some message", "    line")
    assert nag.get_lineno() == 5
    assert nag.get_msg() == "some message"
    assert nag.get_line() == "    line"


def test_nanny_nag_is_exception():
    nag = NannyNag(1, "msg", "line")
    assert isinstance(nag, Exception)


# ---------------------------------------------------------------------------
# process_tokens tests
# ---------------------------------------------------------------------------

def test_process_tokens_clean_simple():
    source = "x = 1\n"
    # Should not raise
    run_process_tokens(source)


def test_process_tokens_clean_indented():
    source = "if True:\n    x = 1\n"
    run_process_tokens(source)


def test_process_tokens_clean_nested():
    source = "if True:\n    if True:\n        x = 1\n"
    run_process_tokens(source)


def test_process_tokens_clean_tabs():
    source = "if True:\n\tx = 1\n"
    run_process_tokens(source)


def test_process_tokens_ambiguous_indent_raises():
    # Tab then space vs space then tab
    source = "if True:\n\tx = 1\n        y = 2\n"
    with pytest.raises(NannyNag):
        run_process_tokens(source)


def test_process_tokens_indent_not_greater():
    # Dedent then indent to same level with different whitespace
    source = "if True:\n    x = 1\n    y = 2\n"
    run_process_tokens(source)


def test_process_tokens_raises_nanny_nag_with_info():
    source = "if True:\n\tx = 1\n        y = 2\n"
    try:
        run_process_tokens(source)
    except NannyNag as nag:
        assert nag.get_lineno() > 0
        assert isinstance(nag.get_msg(), str)
        assert isinstance(nag.get_line(), str)
    else:
        pytest.fail("Expected NannyNag")


def test_process_tokens_empty():
    run_process_tokens("")


def test_process_tokens_only_comment():
    run_process_tokens("# just a comment\n")


def test_process_tokens_blank_lines():
    run_process_tokens("\n\n\n")


# ---------------------------------------------------------------------------
# check() tests
# ---------------------------------------------------------------------------

def test_check_clean_file(tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    # Should not raise or exit
    check(str(p))


def test_check_clean_indented_file(tmp_path):
    p = tmp_path / "clean2.py"
    p.write_text("if True:\n    x = 1\n")
    check(str(p))


def test_check_bad_file_prints(tmp_path, capsys):
    p = tmp_path / "bad.py"
    p.write_text("if True:\n\tx = 1\n        y = 2\n")
    check(str(p))
    captured = capsys.readouterr()
    assert "bad.py" in captured.out


def test_check_nonexistent_file(capsys):
    with pytest.raises(SystemExit):
        check("/nonexistent/path/to/file_xyz.py")


def test_check_directory(tmp_path):
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "a.py").write_text("x = 1\n")
    (d / "b.py").write_text("y = 2\n")
    (d / "notpython.txt").write_text("hello\n")
    check(str(d))


def test_check_directory_with_bad_file(tmp_path, capsys):
    d = tmp_path / "pkg2"
    d.mkdir()
    (d / "good.py").write_text("x = 1\n")
    (d / "bad.py").write_text("if True:\n\tx = 1\n        y = 2\n")
    check(str(d))
    captured = capsys.readouterr()
    assert "bad.py" in captured.out


def test_check_syntax_error_file(tmp_path, capsys):
    p = tmp_path / "syntaxerr.py"
    p.write_text("def f(:\n    pass\n")
    with pytest.raises(SystemExit):
        check(str(p))


def test_check_verbose_output(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, "verbose", 1)
    p = tmp_path / "cleanv.py"
    p.write_text("x = 1\n")
    check(str(p))
    captured = capsys.readouterr()
    assert "Clean bill of health" in captured.out


def test_check_verbose_bad_file(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, "verbose", 1)
    p = tmp_path / "badv.py"
    p.write_text("if True:\n\tx = 1\n        y = 2\n")
    check(str(p))
    captured = capsys.readouterr()
    assert "trouble in tab city" in captured.out


def test_check_filename_only(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, "filename_only", 1)
    p = tmp_path / "badf.py"
    p.write_text("if True:\n\tx = 1\n        y = 2\n")
    check(str(p))
    captured = capsys.readouterr()
    assert "badf.py" in captured.out


# ---------------------------------------------------------------------------
# Module-level attributes
# ---------------------------------------------------------------------------

def test_module_all():
    assert "check" in tabnanny.__all__
    assert "NannyNag" in tabnanny.__all__
    assert "process_tokens" in tabnanny.__all__


def test_module_version():
    assert isinstance(tabnanny.__version__, str)


def test_module_verbose_default():
    assert isinstance(tabnanny.verbose, int)


def test_module_filename_only_default():
    assert isinstance(tabnanny.filename_only, int)