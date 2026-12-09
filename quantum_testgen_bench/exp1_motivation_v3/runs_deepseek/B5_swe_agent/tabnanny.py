import io
import os
import sys
import tokenize

import pytest

import tabnanny
from tabnanny import (
    NannyNag,
    Whitespace,
    check,
    format_witnesses,
    process_tokens,
    _process_tokens,
)


# ---------------------------------------------------------------------------
# Whitespace
# ---------------------------------------------------------------------------

def test_whitespace_empty():
    w = Whitespace("")
    assert w.raw == ""
    assert w.n == 0
    assert w.nt == 0
    assert w.norm == ((), 0)
    assert w.is_simple is True
    assert w.longest_run_of_spaces() == 0
    assert w.indent_level(1) == 0
    assert w.indent_level(8) == 0


def test_whitespace_spaces_only():
    w = Whitespace("    ")
    assert w.n == 4
    assert w.nt == 0
    assert w.norm == ((), 4)
    assert w.is_simple is True
    assert w.longest_run_of_spaces() == 4
    assert w.indent_level(1) == 4
    assert w.indent_level(8) == 4


def test_whitespace_tabs_only():
    w = Whitespace("\t\t")
    assert w.n == 2
    assert w.nt == 2
    assert w.norm == ((0, 2), 0)
    assert w.is_simple is True
    assert w.longest_run_of_spaces() == 1
    assert w.indent_level(1) == 2
    assert w.indent_level(4) == 8
    assert w.indent_level(8) == 16


def test_whitespace_mixed_simple():
    # tab then spaces -> (T*)(S*) form, is_simple
    w = Whitespace("\t  ")
    assert w.n == 3
    assert w.nt == 1
    assert w.norm == ((0, 1), 2)
    assert w.is_simple is True
    assert w.longest_run_of_spaces() == 2
    assert w.indent_level(4) == 4 + 2


def test_whitespace_mixed_complex():
    # space then tab -> not simple
    w = Whitespace(" \t")
    assert w.n == 2
    assert w.nt == 1
    assert w.norm == ((1, 0), 0)
    assert w.is_simple is False
    assert w.longest_run_of_spaces() == 1


def test_whitespace_stops_at_non_whitespace():
    w = Whitespace("  \tx")
    assert w.n == 3
    assert w.nt == 1
    assert w.raw == "  \tx"


def test_whitespace_equal():
    assert Whitespace("  ").equal(Whitespace("  "))
    assert not Whitespace("  ").equal(Whitespace("   "))
    assert Whitespace("\t").equal(Whitespace("\t"))


def test_whitespace_less_simple():
    # simple forms: less iff n < other.n and nt <= other.nt
    assert Whitespace("\t").less(Whitespace("\t\t"))
    assert Whitespace("  ").less(Whitespace("    "))
    assert not Whitespace("    ").less(Whitespace("  "))
    assert not Whitespace("  ").less(Whitespace("  "))


def test_whitespace_less_equal_n_returns_false():
    # self.n >= other.n -> False
    assert not Whitespace("  ").less(Whitespace(" "))
    assert not Whitespace("").less(Whitespace(""))


def test_whitespace_less_complex():
    # space-tab vs tab-space: complex path
    a = Whitespace(" \t")
    b = Whitespace("\t ")
    # a.n == b.n == 2, so less returns False
    assert not a.less(b)
    assert not b.less(a)


def test_whitespace_less_complex_true():
    a = Whitespace(" \t")          # n=2
    b = Whitespace(" \t\t")        # n=3
    assert a.less(b)


def test_not_equal_witness():
    a = Whitespace("  ")
    b = Whitespace("   ")
    w = a.not_equal_witness(b)
    assert w
    for ts, i1, i2 in w:
        assert i1 == a.indent_level(ts)
        assert i2 == b.indent_level(ts)
        assert i1 != i2


def test_not_less_witness():
    a = Whitespace("    ")
    b = Whitespace("  ")
    w = a.not_less_witness(b)
    assert w
    for ts, i1, i2 in w:
        assert i1 == a.indent_level(ts)
        assert i2 == b.indent_level(ts)
        assert i1 >= i2


def test_whitespace_class_constants():
    assert Whitespace.S == ' '
    assert Whitespace.T == '\t'


# ---------------------------------------------------------------------------
# format_witnesses
# ---------------------------------------------------------------------------

def test_format_witnesses_single():
    assert format_witnesses([(8, 1, 2)]) == "at tab size 8"


def test_format_witnesses_multiple():
    assert format_witnesses([(1, 0, 1), (2, 0, 2)]) == "at tab sizes 1, 2"


def test_format_witnesses_empty():
    assert format_witnesses([]) == "at tab size "


# ---------------------------------------------------------------------------
# NannyNag
# ---------------------------------------------------------------------------

def test_nanny_nag_attributes():
    nag = NannyNag(3, "msg", "line")
    assert nag.get_lineno() == 3
    assert nag.get_msg() == "msg"
    assert nag.get_line() == "line"
    assert nag.lineno == 3
    assert nag.msg == "msg"
    assert nag.line == "line"


def test_nanny_nag_is_exception():
    assert issubclass(NannyNag, Exception)
    with pytest.raises(NannyNag):
        raise NannyNag(1, "m", "l")


# ---------------------------------------------------------------------------
# process_tokens
# ---------------------------------------------------------------------------

def _tokens(src):
    return list(tokenize.generate_tokens(io.StringIO(src).readline))


def test_process_tokens_clean():
    process_tokens(_tokens("x = 1\n"))


def test_process_tokens_clean_nested():
    process_tokens(_tokens("if x:\n    y = 1\n    if y:\n        z = 2\n"))


def test_process_tokens_bad_indent_not_greater():
    src = "if x:\n    y = 1\n  z = 2\n"
    with pytest.raises(NannyNag) as ei:
        process_tokens(_tokens(src))
    assert "indent not greater" in ei.value.get_msg()


def test_process_tokens_bad_indent_not_equal():
    src = "if x:\n    y = 1\n        z = 2\n"
    with pytest.raises(NannyNag) as ei:
        process_tokens(_tokens(src))
    assert "indent not equal" in ei.value.get_msg()


def test_process_tokens_tab_space_ambiguity():
    src = "if x:\n\ty = 1\n        z = 2\n"
    with pytest.raises(NannyNag):
        process_tokens(_tokens(src))


def test_process_tokens_empty():
    process_tokens(_tokens(""))


def test_process_tokens_comments_and_blank_lines():
    src = "x = 1\n\n# comment\n\ny = 2\n"
    process_tokens(_tokens(src))


def test_process_tokens_raises_nanny_nag_with_lineno():
    src = "if x:\n    y = 1\n  z = 2\n"
    with pytest.raises(NannyNag) as ei:
        process_tokens(_tokens(src))
    assert ei.value.get_lineno() == 3


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def test_check_clean_file(tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\nif x:\n    y = 2\n")
    check(str(p))


def test_check_bad_file(tmp_path, capsys):
    p = tmp_path / "bad.py"
    p.write_text("if x:\n    y = 1\n  z = 2\n")
    check(str(p))
    out = capsys.readouterr().out
    assert "bad.py" in out


def test_check_directory(tmp_path, capsys):
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "a.py").write_text("x = 1\n")
    (d / "b.py").write_text("if x:\n    y = 1\n  z = 2\n")
    (d / "notpy.txt").write_text("if x:\n    y = 1\n  z = 2\n")
    check(str(d))
    out = capsys.readouterr().out
    assert "b.py" in out
    assert "notpy.txt" not in out


def test_check_nonexistent_file(capsys):
    with pytest.raises(SystemExit):
        check("/nonexistent/path/xyz.py")
    err = capsys.readouterr().err
    assert "I/O Error" in err


def test_check_token_error(tmp_path, capsys):
    p = tmp_path / "tokerr.py"
    p.write_text("x = (1,\n")
    with pytest.raises(SystemExit):
        check(str(p))
    err = capsys.readouterr().err
    assert "Error" in err


def test_check_syntax_error(tmp_path, capsys):
    p = tmp_path / "synerr.py"
    p.write_text("def f(:\n    pass\n")
    with pytest.raises(SystemExit):
        check(str(p))
    err = capsys.readouterr().err
    assert "Error" in err


def test_check_verbose(tmp_path, capsys):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    old = tabnanny.verbose
    tabnanny.verbose = 1
    try:
        check(str(p))
    finally:
        tabnanny.verbose = old
    out = capsys.readouterr().out
    assert "Clean bill of health" in out


def test_check_verbose_bad(tmp_path, capsys):
    p = tmp_path / "bad.py"
    p.write_text("if x:\n    y = 1\n  z = 2\n")
    old = tabnanny.verbose
    tabnanny.verbose = 1
    try:
        check(str(p))
    finally:
        tabnanny.verbose = old
    out = capsys.readouterr().out
    assert "trouble in tab city" in out


def test_check_filename_only(tmp_path, capsys):
    p = tmp_path / "bad.py"
    p.write_text("if x:\n    y = 1\n  z = 2\n")
    old = tabnanny.filename_only
    tabnanny.filename_only = 1
    try:
        check(str(p))
    finally:
        tabnanny.filename_only = old
    out = capsys.readouterr().out
    assert out.strip() == str(p)


# ---------------------------------------------------------------------------
# errprint
# ---------------------------------------------------------------------------

def test_errprint(capsys):
    with pytest.raises(SystemExit) as ei:
        tabnanny.errprint("a", "b", 3)
    assert ei.value.code == 1
    err = capsys.readouterr().err
    assert err == "a b 3\n"


# ---------------------------------------------------------------------------
# module metadata
# ---------------------------------------------------------------------------

def test_module_metadata():
    assert tabnanny.__version__ == "6"
    assert "check" in tabnanny.__all__
    assert "NannyNag" in tabnanny.__all__
    assert "process_tokens" in tabnanny.__all__
