"""Comprehensive pytest suite for the standard-library ``tabnanny`` module."""

import io
import os
import sys
import token as token_mod
import tokenize

import pytest

import tabnanny


def capture(func, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    exit_code = None
    try:
        func(*args, **kwargs)
    except SystemExit as exc:
        exit_code = exc.code
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return exit_code, out.getvalue(), err.getvalue()


@pytest.fixture(autouse=True)
def preserve_module_globals():
    old_verbose = tabnanny.verbose
    old_filename_only = tabnanny.filename_only
    old_argv = list(sys.argv)
    try:
        yield
    finally:
        tabnanny.verbose = old_verbose
        tabnanny.filename_only = old_filename_only
        sys.argv[:] = old_argv


@pytest.fixture(autouse=True)
def reset_flags():
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    yield


def tok(type_, string, start, end, line):
    return tokenize.TokenInfo(type_, string, start, end, line)


def process_source(source):
    tabnanny.process_tokens(
        tokenize.generate_tokens(io.StringIO(source).readline)
    )


TAB = "\t"
SP = " "


# ---------------------------------------------------------------------------
# module metadata
# ---------------------------------------------------------------------------

def test_module_version_and_all():
    assert tabnanny.__version__ == "6"
    assert set(tabnanny.__all__) == {"check", "NannyNag", "process_tokens"}


def test_module_default_flags():
    assert tabnanny.verbose == 0
    assert tabnanny.filename_only == 0


@pytest.mark.parametrize(
    "name",
    ["check", "NannyNag", "process_tokens", "Whitespace",
     "format_witnesses", "errprint", "main", "_process_tokens"],
)
def test_expected_attributes_exist(name):
    assert hasattr(tabnanny, name)


# ---------------------------------------------------------------------------
# errprint
# ---------------------------------------------------------------------------

def test_errprint_joins_args_with_spaces_and_exits():
    code, out, err = capture(tabnanny.errprint, "a", 1, "b")
    assert code == 1
    assert out == ""
    assert err == "a 1 b\n"


def test_errprint_single_arg():
    code, out, err = capture(tabnanny.errprint, "boom")
    assert code == 1
    assert err == "boom\n"


def test_errprint_no_args_just_newline():
    code, out, err = capture(tabnanny.errprint)
    assert code == 1
    assert out == ""
    assert err == "\n"


# ---------------------------------------------------------------------------
# NannyNag
# ---------------------------------------------------------------------------

def test_nanny_nag_is_exception():
    assert issubclass(tabnanny.NannyNag, Exception)


def test_nanny_nag_getters_and_attributes():
    nag = tabnanny.NannyNag(7, "some msg", "    bad line")
    assert nag.get_lineno() == 7
    assert nag.get_msg() == "some msg"
    assert nag.get_line() == "    bad line"
    assert (nag.lineno, nag.msg, nag.line) == (7, "some msg", "    bad line")


def test_nanny_nag_can_be_raised_and_caught():
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        raise tabnanny.NannyNag(3, "m", "l")
    assert excinfo.value.get_lineno() == 3
    assert excinfo.value.get_msg() == "m"
    assert excinfo.value.get_line() == "l"


# ---------------------------------------------------------------------------
# Whitespace
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,n,nt,norm,is_simple",
    [
        ("", 0, 0, ((), 0), True),
        (" ", 1, 0, ((), 1), True),
        ("  ", 2, 0, ((), 2), True),
        ("    ", 4, 0, ((), 4), True),
        (TAB, 1, 1, ((1,), 0), True),
        (TAB + TAB, 2, 2, ((2,), 0), True),
        (SP + TAB, 2, 1, ((0, 1), 0), False),
        (SP + SP + TAB, 3, 1, ((0, 0, 1), 0), False),
        (TAB + SP, 2, 1, ((1,), 1), True),
        (TAB + SP * 3, 4, 1, ((1,), 3), True),
        ("x", 0, 0, ((), 0), True),
        (SP + "x", 1, 0, ((), 1), True),
    ],
)
def test_whitespace_parsing(raw, n, nt, norm, is_simple):
    w = tabnanny.Whitespace(raw)
    assert w.raw == raw
    assert w.n == n
    assert w.nt == nt
    assert w.norm == norm
    assert w.is_simple is is_simple


def test_whitespace_class_constants():
    assert tabnanny.Whitespace.S == " "
    assert tabnanny.Whitespace.T == "\t"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", 0),
        ("   ", 3),
        (TAB, 0),
        (TAB + TAB, 0),
        (TAB + "   ", 3),
        (SP + TAB, 1),
        ("  " + TAB, 2),
        ("    " + TAB, 4),
    ],
)
def test_longest_run_of_spaces(raw, expected):
    assert tabnanny.Whitespace(raw).longest_run_of_spaces() == expected


@pytest.mark.parametrize(
    "raw,tsize,level",
    [
        ("", 1, 0),
        ("", 4, 0),
        (" ", 1, 1),
        ("        ", 4, 8),
        ("        ", 8, 8),
        (TAB, 1, 1),
        (TAB, 4, 4),
        (TAB, 8, 8),
        (TAB + TAB, 4, 8),
        (TAB + TAB, 8, 16),
        (TAB + SP, 4, 5),
        (TAB + "   ", 8, 11),
        (SP + TAB, 4, 4),
        ("  " + TAB, 4, 4),
    ],
)
def test_indent_level(raw, tsize, level):
    assert tabnanny.Whitespace(raw).indent_level(tsize) == level


def test_whitespace_equal_reflexive_and_norm_based():
    a = tabnanny.Whitespace("    ")
    b = tabnanny.Whitespace("    ")
    c = tabnanny.Whitespace(TAB)
    assert a.equal(b)
    assert a.equal(a)
    assert not a.equal(c)
    assert (a.norm == b.norm) == a.equal(b)


def test_spaces_and_tabs_have_distinct_norms():
    assert tabnanny.Whitespace("    ").norm == ((), 4)
    assert tabnanny.Whitespace(TAB).norm == ((1,), 0)
    assert not tabnanny.Whitespace("    ").equal(tabnanny.Whitespace(TAB))


def test_not_equal_witness_reports_tab_sizes():
    left = tabnanny.Whitespace("    ")
    right = tabnanny.Whitespace(TAB)
    witness = left.not_equal_witness(right)
    assert witness
    for ts, i1, i2 in witness:
        assert i1 == left.indent_level(ts)
        assert i2 == right.indent_level(ts)
        assert i1 != i2


def test_not_equal_witness_empty_when_equal():
    a = tabnanny.Whitespace("    ")
    b = tabnanny.Whitespace("    ")
    assert a.not_equal_witness(b) == []


def test_less_and_not_less_witness():
    smaller = tabnanny.Whitespace("")
    bigger = tabnanny.Whitespace(" ")
    assert smaller.less(bigger)
    assert not bigger.less(smaller)
    witness = bigger.not_less_witness(smaller)
    assert witness
    for ts, i1, i2 in witness:
        assert i1 == bigger.indent_level(ts)
        assert i2 == smaller.indent_level(ts)
        assert i1 >= i2


def test_less_simple_case_uses_tab_counts():
    a = tabnanny.Whitespace(TAB)
    b = tabnanny.Whitespace(TAB * 2)
    assert a.is_simple and b.is_simple
    assert a.less(b)
    assert not b.less(a)


def test_less_reflexive_is_false():
    w = tabnanny.Whitespace("    ")
    assert not w.less(w)


# ---------------------------------------------------------------------------
# format_witnesses
# ---------------------------------------------------------------------------

def test_format_witnesses_single():
    assert tabnanny.format_witnesses([(1, 0, 1)]) == "at tab size 1"


def test_format_witnesses_multiple():
    got = tabnanny.format_witnesses([(1, 0, 1), (2, 1, 2)])
    assert got == "at tab sizes 1, 2"


def test_format_witnesses_empty():
    # No tuples -> unchanged prefix (singular) joined with an empty list,
    # producing a trailing space.
    assert tabnanny.format_witnesses([]) == "at tab size "


# ---------------------------------------------------------------------------
# process_tokens
# ---------------------------------------------------------------------------

def test_process_tokens_clean_source():
    process_source("def f():\n    return 1\n")


def test_process_tokens_empty_source():
    process_source("")


def test_process_tokens_tab_indentation_ok():
    process_source("def f():\n\treturn 1\n")


def test_process_tokens_nested_ok():
    process_source("def f():\n    if 1:\n        return 1\n    return 2\n")


def test_process_tokens_ambiguous_raises_nanny_nag():
    src = "if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n"
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        process_source(src)
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert "inconsistent use of tabs and spaces" in nag.get_msg()


def test_process_tokens_wraps_taberror_from_tokenizer():
    src = "if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n"
    gen = tokenize.generate_tokens(io.StringIO(src).readline)
    with pytest.raises(tabnanny.NannyNag):
        tabnanny.process_tokens(gen)


def test_process_tokens_indent_not_greater_branch():
    toks = [
        tok(token_mod.NAME, "if", (1, 0), (1, 2), "if 1:\n"),
        tok(token_mod.NUMBER, "1", (1, 3), (1, 4), "if 1:\n"),
        tok(token_mod.OP, ":", (1, 4), (1, 5), "if 1:\n"),
        tok(token_mod.NEWLINE, "\n", (1, 5), (1, 6), "if 1:\n"),
        tok(token_mod.INDENT, "    ", (2, 0), (2, 4), "    pass\n"),
        tok(token_mod.NAME, "pass", (2, 4), (2, 8), "    pass\n"),
        tok(token_mod.NEWLINE, "\n", (2, 8), (2, 9), "    pass\n"),
        tok(token_mod.INDENT, "  ", (3, 0), (3, 2), "  pass\n"),
        tok(token_mod.NAME, "pass", (3, 2), (3, 6), "  pass\n"),
    ]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(toks))
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_msg().startswith("indent not greater e.g.")
    assert nag.get_line() == "  pass\n"


def test_process_tokens_indent_not_equal_branch():
    toks = [
        tok(token_mod.NAME, "if", (1, 0), (1, 2), "if 1:\n"),
        tok(token_mod.NUMBER, "1", (1, 3), (1, 4), "if 1:\n"),
        tok(token_mod.OP, ":", (1, 4), (1, 5), "if 1:\n"),
        tok(token_mod.NEWLINE, "\n", (1, 5), (1, 6), "if 1:\n"),
        tok(token_mod.INDENT, "    ", (2, 0), (2, 4), "    pass\n"),
        tok(token_mod.NAME, "pass", (2, 4), (2, 8), "    pass\n"),
        tok(token_mod.NEWLINE, "\n", (2, 8), (2, 9), "    pass\n"),
        tok(token_mod.DEDENT, "", (3, 0), (3, 0), ""),
        tok(token_mod.NAME, "x", (3, 0), (3, 1), TAB + "x\n"),
    ]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(toks))
    nag = excinfo.value
    assert nag.get_msg().startswith("indent not equal e.g.")


def test_process_tokens_accepts_generator():
    def gen():
        yield tok(token_mod.NAME, "x", (1, 0), (1, 1), "x = 1\n")
        yield tok(token_mod.OP, "=", (1, 2), (1, 3), "x = 1\n")
        yield tok(token_mod.NUMBER, "1", (1, 4), (1, 5), "x = 1\n")
        yield tok(token_mod.NEWLINE, "\n", (1, 5), (1, 6), "x = 1\n")

    tabnanny.process_tokens(gen())


# ---------------------------------------------------------------------------
# check()
# ---------------------------------------------------------------------------

def test_check_clean_file_no_output(tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("def f():\n    return 1\n")
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert out == ""
    assert err == ""


def test_check_ambiguous_file_reports(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert err == ""
    assert str(p) in out
    assert "3" in out
    assert repr(SP * 8 + "pass") in out


def test_check_filename_only(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    tabnanny.filename_only = 1
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert out.strip() == str(p)


def test_check_verbose_reports_trouble(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    tabnanny.verbose = 1
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert "trouble in tab city" in out
    assert "offending line:" in out


def test_check_verbose_clean_file(tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    tabnanny.verbose = 2
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert "checking" in out
    assert "Clean bill of health." in out


def test_check_missing_file_exits(tmp_path):
    missing = tmp_path / "nope.py"
    code, out, err = capture(tabnanny.check, str(missing))
    assert code == 1
    assert "I/O Error" in err


def test_check_token_error_exits(tmp_path):
    p = tmp_path / "tok.py"
    p.write_text("if 1:\n    pass\n(\n")
    code, out, err = capture(tabnanny.check, str(p))
    assert code == 1
    assert "Token Error" in err


def test_check_indentation_error_exits(tmp_path):
    p = tmp_path / "indent.py"
    p.write_text("if 1:\n    pass\n  pass\n")
    code, out, err = capture(tabnanny.check, str(p))
    assert code == 1
    assert "Indentation Error" in err


def test_check_directory_recurses(tmp_path):
    sub = tmp_path / "pkg"
    sub.mkdir()
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")
    bad = sub / "bad.py"
    bad.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    (tmp_path / "notes.txt").write_text("not python\n")

    code, out, err = capture(tabnanny.check, str(tmp_path))
    assert code is None
    assert str(bad) in out
    assert str(clean) not in out
    assert "notes.txt" not in out


def test_check_directory_verbose_lists(tmp_path):
    (tmp_path / "clean.py").write_text("x = 1\n")
    tabnanny.verbose = 1
    code, out, err = capture(tabnanny.check, str(tmp_path))
    assert code is None
    assert "listing directory" in out


def test_check_file_with_space_in_name_is_quoted(tmp_path):
    p = tmp_path / "sp ace.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert out.lstrip().startswith('"')


def test_check_file_with_space_verbose_not_quoted(tmp_path):
    p = tmp_path / "sp ace.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    tabnanny.verbose = 1
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert "trouble in tab city" in out


def test_check_empty_file(tmp_path):
    p = tmp_path / "empty.py"
    p.write_text("")
    code, out, err = capture(tabnanny.check, str(p))
    assert code is None
    assert out == ""
    assert err == ""


def test_check_symlinked_file_checked_directly(tmp_path):
    real = tmp_path / "real.py"
    real.write_text("x = 1\n")
    link = tmp_path / "link.py"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported on this platform")
    code, out, err = capture(tabnanny.check, str(link))
    assert code is None
    assert err == ""


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def test_main_no_args_prints_usage(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny"])
    code, out, err = capture(tabnanny.main)
    assert code == 1
    assert "Usage:" in err


def test_main_bad_option(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-x"])
    code, out, err = capture(tabnanny.main)
    assert code == 1
    assert "not recognized" in err


def test_main_verbose_flag(monkeypatch, tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", str(p)])
    code, out, err = capture(tabnanny.main)
    assert code is None
    assert tabnanny.verbose == 1
    assert "Clean bill of health." in out


def test_main_double_verbose(monkeypatch, tmp_path):
    p = tmp_path / "clean.py"
    p.write_text("x = 1\n")
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-vv", str(p)])
    code, out, err = capture(tabnanny.main)
    assert code is None
    assert tabnanny.verbose == 2
    assert "checking" in out


def test_main_quiet_flag(monkeypatch, tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("if 1:\n" + TAB + "pass\n" + SP * 8 + "pass\n")
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-q", "-q", str(p)])
    code, out, err = capture(tabnanny.main)
    assert code is None
    assert tabnanny.filename_only == 2
    assert out.strip() == str(p)
