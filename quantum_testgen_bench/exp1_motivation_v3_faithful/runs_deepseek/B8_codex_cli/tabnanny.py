"""Comprehensive pytest suite for the installed ``tabnanny`` module.

These tests import the *real* installed ``tabnanny`` package (never the local
read-only copy) and exercise its functions, classes, branches, edge cases and
behavioural invariants.
"""

import io
import os
import sys
import tokenize

import pytest

import tabnanny as tn
from tabnanny import NannyNag, Whitespace


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def token(ttype, string, srow, scol, erow, ecol, line):
    """Build a token tuple in the shape expected by process_tokens()."""
    return (ttype, string, (srow, scol), (erow, ecol), line)


def nanny_from_source(source):
    """Return the NannyNag raised while tokenising *source*."""
    return nanny_from_tokens(tokenize.generate_tokens(io.StringIO(source).readline))


def nanny_from_tokens(tokens):
    with pytest.raises(NannyNag) as excinfo:
        tn.process_tokens(tokens)
    return excinfo.value


BAD_SOURCE = "if 1:\n        x = 1\n\ty = 2\n"
BAD_LINE = "\ty = 2"


# --------------------------------------------------------------------------
# module surface
# --------------------------------------------------------------------------

def test_version_is_string_six():
    assert tn.__version__ == "6"
    assert isinstance(tn.__version__, str)


def test_all_exports_exact():
    assert tn.__all__ == ["check", "NannyNag", "process_tokens"]


def test_public_names_exist_and_are_callable_or_class():
    assert callable(tn.check)
    assert callable(tn.process_tokens)
    assert callable(tn.format_witnesses)
    assert callable(tn.errprint)
    assert callable(tn.main)
    assert callable(tn._process_tokens)
    assert isinstance(tn.NannyNag, type)
    assert isinstance(tn.Whitespace, type)


def test_module_is_the_installed_tabnanny():
    # Must come from the real package, not the local read-only snapshot.
    assert os.path.basename(tn.__file__) == "tabnanny.py"
    assert "target_source_readonly" not in tn.__file__


def test_globals_start_at_zero():
    # Defaults as documented by the source (may be mutated by check/main only).
    assert isinstance(tn.verbose, int)
    assert isinstance(tn.filename_only, int)


def test_whitespace_class_constants():
    assert Whitespace.S == " "
    assert Whitespace.T == "\t"


# --------------------------------------------------------------------------
# Whitespace construction and attributes
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, n, nt, norm, simple",
    [
        ("", 0, 0, ((), 0), True),
        (" ", 1, 0, ((), 1), True),
        ("  ", 2, 0, ((), 2), True),
        ("    ", 4, 0, ((), 4), True),
        ("\t", 1, 1, ((1,), 0), True),
        ("\t\t", 2, 2, ((2,), 0), True),
        ("\t ", 2, 1, ((1,), 1), True),
        (" \t", 2, 1, ((0, 1), 0), False),
        ("   \t", 4, 1, ((0, 0, 0, 1), 0), False),
        ("\t  \t", 4, 2, ((1, 0, 1), 0), False),
        (" \t\t ", 4, 2, ((1, 1), 1), False),
    ],
)
def test_whitespace_attributes(raw, n, nt, norm, simple):
    w = Whitespace(raw)
    assert w.raw == raw
    assert w.n == n
    assert w.nt == nt
    assert w.norm == norm
    assert w.is_simple is simple


@pytest.mark.parametrize(
    "raw", ["", " ", "\t", "  ", "\t ", " \t", "   \t", "\t\t", "\t  \t"]
)
def test_whitespace_derived_invariants(raw):
    w = Whitespace(raw)
    assert w.n == len(raw)
    assert w.nt == raw.count("\t")
    assert w.is_simple == (len(w.norm[0]) <= 1)
    count, trailing = w.norm
    assert w.longest_run_of_spaces() == max(len(count) - 1, trailing)
    assert w.longest_run_of_spaces() >= 0


@pytest.mark.parametrize(
    "raw, n, nt",
    [
        ("x", 0, 0),
        ("x  ", 0, 0),
        ("x\t", 0, 0),
        ("\nx", 0, 0),
        ("# comment", 0, 0),
        ("  x", 2, 0),
        ("code\tcode", 0, 0),
    ],
)
def test_whitespace_stops_at_first_non_whitespace(raw, n, nt):
    # Counting covers exactly the leading run of spaces/tabs.
    w = Whitespace(raw)
    leading = len(raw) - len(raw.lstrip(Whitespace.S + Whitespace.T))
    assert w.n == leading
    assert w.n == n
    assert w.nt == raw[:leading].count(Whitespace.T)
    assert w.nt == nt


def test_whitespace_only_leading_whitespace_counts():
    w = Whitespace("  \tx  \t")
    assert w.raw == "  \tx  \t"
    assert w.n == 3          # two spaces + one tab are leading whitespace
    assert w.nt == 1
    assert w.norm == ((0, 0, 1), 0)  # tab sits after a run of two spaces
    assert w.is_simple is False


# --------------------------------------------------------------------------
# longest_run_of_spaces
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("", 0),
        (" ", 1),
        ("    ", 4),
        ("\t", 0),
        ("\t\t", 0),
        ("\t ", 1),
        (" \t", 1),
        ("   \t", 3),
        ("\t  \t", 2),
        ("\t    \t", 4),
    ],
)
def test_longest_run_of_spaces(raw, expected):
    assert Whitespace(raw).longest_run_of_spaces() == expected


# --------------------------------------------------------------------------
# indent_level
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, ts, expected",
    [
        ("", 1, 0),
        ("", 8, 0),
        (" ", 1, 1),
        (" ", 4, 1),
        ("    ", 1, 4),
        ("    ", 8, 4),
        ("\t", 1, 1),
        ("\t", 4, 4),
        ("\t", 8, 8),
        ("\t\t", 8, 16),
        ("\t ", 4, 5),
        (" \t", 4, 4),
        (" \t", 8, 8),
        ("   \t", 4, 4),
        ("   \t", 8, 8),
        ("\t  \t", 4, 8),
        ("\t  \t", 1, 4),
    ],
)
def test_indent_level_values(raw, ts, expected):
    assert Whitespace(raw).indent_level(ts) == expected


def test_indent_level_spaces_independent_of_tabsize():
    w = Whitespace("      ")  # six spaces
    for ts in (1, 2, 4, 8, 16):
        assert w.indent_level(ts) == 6


def test_indent_level_tabs_scale_with_tabsize():
    w = Whitespace("\t\t\t")  # three tabs
    for ts in (1, 2, 3, 4, 8):
        assert w.indent_level(ts) == 3 * ts


# --------------------------------------------------------------------------
# equal / less and their witnesses
# --------------------------------------------------------------------------

WS_SAMPLES = ["", " ", "  ", "   ", "    ", "\t", "\t\t", "\t\t\t",
              " \t", "\t ", "  \t", "\t  ", " \t ", "\t \t", "        "]


def test_equal_matches_normal_form():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            assert Whitespace(a).equal(Whitespace(b)) == (
                Whitespace(a).norm == Whitespace(b).norm
            )


def test_equal_reflexive_and_symmetric():
    for a in WS_SAMPLES:
        assert Whitespace(a).equal(Whitespace(a)) is True
        for b in WS_SAMPLES:
            ab = Whitespace(a).equal(Whitespace(b))
            ba = Whitespace(b).equal(Whitespace(a))
            assert ab == ba


def test_equal_specific():
    assert Whitespace("  ").equal(Whitespace("  ")) is True
    assert Whitespace("  ").equal(Whitespace("\t")) is False
    assert Whitespace(" \t").equal(Whitespace(" \t")) is True


def _brute_force_less(a, b, limit=200):
    wa, wb = Whitespace(a), Whitespace(b)
    return all(
        wa.indent_level(ts) < wb.indent_level(ts) for ts in range(1, limit + 1)
    )


def test_less_matches_definition_on_samples():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            assert Whitespace(a).less(Whitespace(b)) == _brute_force_less(a, b)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("", " ", True),
        ("", "\t", True),
        (" ", "  ", True),
        ("\t", "\t\t", True),
        ("  ", "    ", True),
        # equal length is never strictly less
        (" ", " ", False),
        (" ", "\t", False),
        ("\t", " ", False),
        ("  ", "\t\t", False),
        # special simple case: same length but more tabs is not "less"
        ("\t", "  ", False),
        # empty is not less than empty
        ("", "", False),
    ],
)
def test_less_examples(a, b, expected):
    assert Whitespace(a).less(Whitespace(b)) is expected


def test_less_positive_implies_pointwise_smaller():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            if Whitespace(a).less(Whitespace(b)):
                for ts in range(1, 201):
                    assert Whitespace(a).indent_level(ts) < Whitespace(b).indent_level(ts)


def test_not_less_witness_consistent():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            if not Whitespace(a).less(Whitespace(b)):
                witness = Whitespace(a).not_less_witness(Whitespace(b))
                assert witness, "witness must be non-empty when not less"
                for ts, i1, i2 in witness:
                    assert isinstance(ts, int) and ts >= 1
                    assert i1 >= i2
                    assert i1 == Whitespace(a).indent_level(ts)
                    assert i2 == Whitespace(b).indent_level(ts)


def test_not_equal_witness_consistent():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            wa, wb = Whitespace(a), Whitespace(b)
            if not wa.equal(wb):
                witness = wa.not_equal_witness(wb)
                assert witness, "witness must be non-empty when not equal"
                for ts, i1, i2 in witness:
                    assert ts >= 1
                    assert i1 != i2
                    assert i1 == wa.indent_level(ts)
                    assert i2 == wb.indent_level(ts)
            else:
                assert wa.not_equal_witness(wb) == []


def test_witness_shapes_are_tuples():
    witness = Whitespace("    ").not_less_witness(Whitespace(" "))
    assert isinstance(witness, list)
    assert all(isinstance(item, tuple) and len(item) == 3 for item in witness)


# --------------------------------------------------------------------------
# format_witnesses
# --------------------------------------------------------------------------

def test_format_witnesses_empty():
    assert tn.format_witnesses([]) == "at tab size "


def test_format_witnesses_single_uses_singular():
    assert tn.format_witnesses([(1, 2, 3)]) == "at tab size 1"


def test_format_witnesses_multiple_uses_plural():
    assert tn.format_witnesses([(1, 2, 3), (8, 1, 1)]) == "at tab sizes 1, 8"


def test_format_witnesses_accepts_sequences_of_tuples():
    assert tn.format_witnesses([(2, 0, 1), (4, 1, 1)]) == "at tab sizes 2, 4"
    assert tn.format_witnesses(((2, 0, 1), (4, 1, 1))) == "at tab sizes 2, 4"


def test_format_witnesses_requires_a_sized_iterable():
    # The implementation calls len(w); a bare generator is unsupported.
    with pytest.raises(TypeError):
        tn.format_witnesses((tup for tup in [(1, 0, 0)]))


# --------------------------------------------------------------------------
# NannyNag exception
# --------------------------------------------------------------------------

def test_nanny_nag_is_exception_and_stores_fields():
    nag = NannyNag(7, "some message", "    line\n")
    assert isinstance(nag, Exception)
    assert nag.lineno == 7
    assert nag.msg == "some message"
    assert nag.line == "    line\n"
    assert nag.get_lineno() == 7
    assert nag.get_msg() == "some message"
    assert nag.get_line() == "    line\n"


def test_nanny_nag_can_be_raised_and_caught():
    with pytest.raises(NannyNag) as excinfo:
        raise NannyNag(1, "m", "l")
    assert excinfo.value.get_msg() == "m"
    assert excinfo.value.lineno == 1
    assert excinfo.value.line == "l"


# --------------------------------------------------------------------------
# process_tokens / _process_tokens
# --------------------------------------------------------------------------

def test_process_tokens_clean_source_returns_none():
    src = "if 1:\n    x = 1\n    if 2:\n        y = 2\n"
    assert tn.process_tokens(tokenize.generate_tokens(io.StringIO(src).readline)) is None


def test_process_tokens_tabs_only_clean():
    src = "if 1:\n\tx = 1\n\tif 2:\n\t\ty = 2\n"
    assert tn.process_tokens(tokenize.generate_tokens(io.StringIO(src).readline)) is None


def test_process_tokens_wraps_taberror_as_nannynag():
    def gen():
        yield token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x\n")
        raise TabError("boom", ("<file>", 5, 3, "   z"))

    nag = nanny_from_tokens(gen())
    assert nag.get_lineno() == 5
    assert nag.get_msg() == "boom"
    assert nag.get_line() == "   z"


def test_process_tokens_real_ambiguous_source_raises_nannynag():
    nag = nanny_from_source(BAD_SOURCE)
    assert isinstance(nag, NannyNag)
    assert nag.get_lineno() == 3
    assert nag.get_line() == BAD_LINE


def test_process_tokens_delegates_to_process_tokens_impl():
    # process_tokens should be a thin wrapper around _process_tokens.
    calls = []

    def fake(tokens):
        for tok in tokens:
            calls.append(tok)

    original = tn._process_tokens
    try:
        tn._process_tokens = fake
        tokenlist = [token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x\n")]
        tn.process_tokens(iter(tokenlist))
    finally:
        tn._process_tokens = original
    assert calls == tokenlist


def test_process_tokens_impl_indent_not_greater():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.INDENT, "  ", 2, 0, 2, 2, "  y = 1\n"),
        token(tokenize.NEWLINE, "\n", 2, 2, 2, 3, "  y = 1\n"),
        token(tokenize.INDENT, " ", 3, 0, 3, 1, " z = 1\n"),
    ]
    nag = nanny_from_tokens(iter(toks))
    assert nag.get_lineno() == 3
    assert nag.get_line() == " z = 1\n"
    assert nag.get_msg().startswith("indent not greater e.g. ")
    assert nag.get_msg() == "indent not greater e.g. at tab sizes 1, 2, 3"


def test_process_tokens_impl_indent_not_equal():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.NAME, "x", 2, 2, 2, 3, "  x = 1\n"),
    ]
    nag = nanny_from_tokens(iter(toks))
    assert nag.get_lineno() == 2
    assert nag.get_line() == "  x = 1\n"
    assert nag.get_msg() == "indent not equal e.g. at tab sizes 1, 2, 3"


def test_process_tokens_impl_skips_junk_after_newline():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.COMMENT, "# c", 2, 3, 2, 6, "   # c\n"),
        token(tokenize.NL, "\n", 2, 6, 2, 7, "\n"),
        token(tokenize.NAME, "x", 3, 0, 3, 1, "x = 1\n"),
    ]
    assert tn._process_tokens(iter(toks)) is None


def test_process_tokens_impl_dedent_pops_and_resets():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.INDENT, "  ", 2, 0, 2, 2, "  y = 1\n"),
        token(tokenize.NEWLINE, "\n", 2, 2, 2, 3, "  y = 1\n"),
        token(tokenize.NAME, "y", 3, 2, 3, 3, "  y = 1\n"),
        token(tokenize.DEDENT, "", 3, 2, 3, 2, ""),
        token(tokenize.NAME, "z", 3, 0, 3, 1, "z = 1\n"),
    ]
    assert tn._process_tokens(iter(toks)) is None


def test_process_tokens_impl_endmarker_matches_empty_seed():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.ENDMARKER, "", 2, 0, 2, 0, ""),
    ]
    assert tn._process_tokens(iter(toks)) is None


# --------------------------------------------------------------------------
# errprint
# --------------------------------------------------------------------------

def test_errprint_joins_args_and_exits(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tn.errprint("A", 1, "B")
    assert excinfo.value.code == 1
    assert capsys.readouterr().err == "A 1 B\n"


def test_errprint_single_argument(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tn.errprint("only")
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert out.err == "only\n"
    assert out.out == ""


# --------------------------------------------------------------------------
# check()
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_globals(monkeypatch):
    monkeypatch.setattr(tn, "verbose", 0)
    monkeypatch.setattr(tn, "filename_only", 0)
    yield


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "good.py").write_text("if 1:\n    x = 1\n")
    (tmp_path / "bad.py").write_text(BAD_SOURCE)
    (tmp_path / "note.txt").write_text("not python\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "inner.py").write_text(BAD_SOURCE)
    (sub / "readme.md").write_text("docs\n")
    return tmp_path


def test_check_clean_file_is_silent(capsys, tree):
    assert tn.check(str(tree / "good.py")) is None
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""


def test_check_bad_file_reports_line(capsys, tree):
    bad = str(tree / "bad.py")
    nag = nanny_from_source(BAD_SOURCE)
    assert tn.check(bad) is None
    out = capsys.readouterr()
    assert out.out == "%s %d %r\n" % (bad, nag.get_lineno(), nag.get_line())
    assert out.err == ""


def test_check_filename_only_prints_path(capsys, tree, monkeypatch):
    monkeypatch.setattr(tn, "filename_only", 1)
    bad = str(tree / "bad.py")
    tn.check(bad)
    assert capsys.readouterr().out == bad + "\n"


def test_check_quotes_filename_containing_space(capsys, tmp_path):
    spaced = tmp_path / "with space.py"
    spaced.write_text(BAD_SOURCE)
    path = str(spaced)
    assert " " in path
    nag = nanny_from_source(BAD_SOURCE)
    tn.check(path)
    out = capsys.readouterr().out
    assert out == '"%s" %d %r\n' % (path, nag.get_lineno(), nag.get_line())


def test_check_verbose_reports_trouble(capsys, tree, monkeypatch):
    monkeypatch.setattr(tn, "verbose", 1)
    bad = str(tree / "bad.py")
    nag = nanny_from_source(BAD_SOURCE)
    tn.check(bad)
    out = capsys.readouterr().out
    assert out == (
        "%r: *** Line %d: trouble in tab city! ***\n"
        "offending line: %r\n"
        "%s\n" % (bad, nag.get_lineno(), nag.get_line(), nag.get_msg())
    )


def test_check_verbose_reports_clean(capsys, tree, monkeypatch):
    monkeypatch.setattr(tn, "verbose", 1)
    good = str(tree / "good.py")
    tn.check(good)
    assert capsys.readouterr().out == "%r: Clean bill of health.\n" % (good,)


def test_check_verbose_level_two_announces_file(capsys, tree, monkeypatch):
    monkeypatch.setattr(tn, "verbose", 2)
    good = str(tree / "good.py")
    tn.check(good)
    out = capsys.readouterr().out
    assert out == (
        "checking %r ...\n" % (good,)
        + "%r: Clean bill of health.\n" % (good,)
    )


def test_check_directory_recurses_and_filters(capsys, tree):
    tn.check(str(tree))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
    expected = {
        "%s 3 %r" % (str(tree / "bad.py"), BAD_LINE),
        "%s 3 %r" % (str(tree / "sub" / "inner.py"), BAD_LINE),
    }
    assert set(lines) == expected
    assert len(lines) == 2  # note.txt and readme.md ignored


def test_check_verbose_lists_directory(capsys, tree, monkeypatch):
    monkeypatch.setattr(tn, "verbose", 1)
    tn.check(str(tree))
    out = capsys.readouterr().out
    assert "%r: listing directory\n" % (str(tree),) in out
    assert "%r: listing directory\n" % (str(tree / "sub"),) in out


def test_check_missing_file_reports_io_error(capsys, tree):
    missing = str(tree / "nope.py")
    with pytest.raises(SystemExit) as excinfo:
        tn.check(missing)
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("%r: I/O Error: " % (missing,))
    assert "No such file" in out.err


def test_check_token_error_branch(capsys, tmp_path):
    bad = tmp_path / "tokerr.py"
    bad.write_text("f = (1\n")
    with pytest.raises(SystemExit) as excinfo:
        tn.check(str(bad))
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert out.err.startswith("%r: Token Error: " % (str(bad),))


def test_check_indentation_error_branch(capsys, tmp_path):
    bad = tmp_path / "indent.py"
    bad.write_text("if 1:\n    x = 1\n  y = 2\n")
    with pytest.raises(SystemExit) as excinfo:
        tn.check(str(bad))
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert out.err.startswith("%r: Indentation Error: " % (str(bad),))


def test_check_syntax_error_branch(capsys, tmp_path, monkeypatch):
    path = tmp_path / "syntax.py"
    path.write_text("x = 1\n")

    def boom(readline):
        raise SyntaxError("bad syntax")

    monkeypatch.setattr(tn.tokenize, "generate_tokens", boom)
    with pytest.raises(SystemExit) as excinfo:
        tn.check(str(path))
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert out.err.startswith("%r: Syntax Error: " % (str(path),))


def test_check_directory_ignores_non_python_files(capsys, tmp_path):
    (tmp_path / "note.txt").write_text("hello\n")
    (tmp_path / "data.json").write_text("{}\n")
    assert tn.check(str(tmp_path)) is None
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------
# main()
# --------------------------------------------------------------------------

def test_main_clean_file(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", str(tree / "good.py")])
    assert tn.main() is None
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""


def test_main_no_args_usage(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny"])
    with pytest.raises(SystemExit) as excinfo:
        tn.main()
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert err == "Usage: tabnanny [-v] file_or_directory ...\n"


def test_main_bad_option(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-x"])
    with pytest.raises(SystemExit) as excinfo:
        tn.main()
    assert excinfo.value.code == 1
    assert "not recognized" in capsys.readouterr().err


def test_main_q_flag_prints_filename_only(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-q", str(tree / "bad.py")])
    assert tn.main() is None
    assert capsys.readouterr().out == str(tree / "bad.py") + "\n"


def test_main_v_flag_sets_verbose_and_reports_clean(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", str(tree / "good.py")])
    assert tn.main() is None
    assert tn.verbose == 1
    assert capsys.readouterr().out == "%r: Clean bill of health.\n" % (str(tree / "good.py"),)


def test_main_flags_accumulate(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-q", "-q", str(tree / "bad.py")])
    assert tn.main() is None
    assert tn.filename_only == 2
    assert capsys.readouterr().out == str(tree / "bad.py") + "\n"


def test_main_multiple_v_accumulate(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", "-v", str(tree / "good.py")])
    assert tn.main() is None
    assert tn.verbose == 2
    out = capsys.readouterr().out
    assert "checking %r ..." % (str(tree / "good.py"),) in out
    assert "Clean bill of health." in out


def test_main_accepts_directory(capsys, tree, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabnanny", str(tree)])
    assert tn.main() is None
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
    assert set(lines) == {
        "%s 3 %r" % (str(tree / "bad.py"), BAD_LINE),
        "%s 3 %r" % (str(tree / "sub" / "inner.py"), BAD_LINE),
    }

# --------------------------------------------------------------------------
# additional edge-case / invariant coverage (refinement pass)
# --------------------------------------------------------------------------

def test_less_is_irreflexive():
    for a in WS_SAMPLES:
        assert Whitespace(a).less(Whitespace(a)) is False


def test_less_is_asymmetric():
    for a in WS_SAMPLES:
        for b in WS_SAMPLES:
            assert not (
                Whitespace(a).less(Whitespace(b))
                and Whitespace(b).less(Whitespace(a))
            )


def test_equal_depends_only_on_normal_form():
    # Trailing code past the leading whitespace does not change normal form.
    assert Whitespace("  ").equal(Whitespace("  x")) is True
    assert Whitespace("  x").equal(Whitespace("  y")) is True
    assert Whitespace("  \tx").equal(Whitespace("  \t")) is True
    assert Whitespace("  ").equal(Whitespace("   ")) is False


def test_indent_level_with_large_tabsize():
    # A single tab jumps to the next multiple of the tab size.
    assert Whitespace("   \t").indent_level(100) == 100
    assert Whitespace("\t\t").indent_level(1) == 2


def test_whitespace_norm_structure():
    for a in WS_SAMPLES:
        count, trailing = Whitespace(a).norm
        assert isinstance(count, tuple)
        assert all(isinstance(x, int) and x >= 0 for x in count)
        assert isinstance(trailing, int) and trailing >= 0


def test_process_tokens_impl_raises_directly():
    toks = [
        token(tokenize.NEWLINE, "\n", 1, 0, 1, 1, "x = 1\n"),
        token(tokenize.INDENT, "  ", 2, 0, 2, 2, "  y = 1\n"),
        token(tokenize.NEWLINE, "\n", 2, 2, 2, 3, "  y = 1\n"),
        token(tokenize.INDENT, " ", 3, 0, 3, 1, " z = 1\n"),
    ]
    with pytest.raises(NannyNag):
        tn._process_tokens(iter(toks))


def test_process_tokens_never_leaks_taberror():
    nag = nanny_from_source(BAD_SOURCE)
    assert not isinstance(nag, TabError)
    assert nag.get_msg() == "inconsistent use of tabs and spaces in indentation"


def test_check_reports_every_python_file_in_dir(capsys, tmp_path):
    (tmp_path / "a.py").write_text(BAD_SOURCE)
    (tmp_path / "b.py").write_text(BAD_SOURCE)
    tn.check(str(tmp_path))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
    assert set(lines) == {
        "%s 3 %r" % (str(tmp_path / "a.py"), BAD_LINE),
        "%s 3 %r" % (str(tmp_path / "b.py"), BAD_LINE),
    }


def test_main_continues_after_a_bad_file(capsys, tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text(BAD_SOURCE)
    (tmp_path / "b.py").write_text(BAD_SOURCE)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tabnanny", str(tmp_path / "a.py"), str(tmp_path / "b.py")],
    )
    assert tn.main() is None
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
    assert len(lines) == 2


def test_check_follows_symlinked_file(capsys, tmp_path):
    target = tmp_path / "real.py"
    target.write_text("if 1:\n    x = 1\n")
    link = tmp_path / "link.py"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported on this platform")
    assert tn.check(str(link)) is None
    assert capsys.readouterr().out == ""


def test_check_does_not_recurse_into_symlinked_directory(capsys, tmp_path):
    real = tmp_path / "realdir"
    real.mkdir()
    (real / "bad.py").write_text(BAD_SOURCE)
    link = tmp_path / "linkdir"
    try:
        os.symlink(real, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks not supported on this platform")
    # Symlinked directories are not descended; they fall through to the file
    # branch, which reports an I/O error instead of a nag.
    with pytest.raises(SystemExit) as excinfo:
        tn.check(str(link))
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert "I/O Error" in out.err
    assert out.out == ""


def test_errprint_no_args(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tn.errprint()
    assert excinfo.value.code == 1
    assert capsys.readouterr().err == "\n"


def test_numeric_and_boolean_return_types():
    w = Whitespace("  ")
    other = Whitespace("    ")
    assert type(w.indent_level(4)) is int
    assert type(w.longest_run_of_spaces()) is int
    assert type(w.equal(Whitespace("  "))) is bool
    assert type(w.less(other)) is bool
    assert type(w.is_simple) is bool
    assert type(w.n) is int and type(w.nt) is int


def test_not_less_witness_known_values():
    assert Whitespace("  ").not_less_witness(Whitespace(" ")) == [
        (1, 2, 1),
        (2, 2, 1),
        (3, 2, 1),
    ]


def test_not_equal_witness_known_values():
    assert Whitespace(" ").not_equal_witness(Whitespace("\t")) == [(2, 1, 2)]


def test_empty_whitespace_is_the_seed():
    assert Whitespace("").less(Whitespace(" ")) is True
    assert Whitespace("").less(Whitespace("\t")) is True
    assert Whitespace("").equal(Whitespace("")) is True
    assert Whitespace("").less(Whitespace("")) is False
    assert Whitespace("").n == 0 and Whitespace("").nt == 0


def test_process_tokens_clean_nested_tabs():
    src = "def f():\n\tif 1:\n\t\treturn 1\n\treturn 0\n"
    assert tn.process_tokens(tokenize.generate_tokens(io.StringIO(src).readline)) is None


def test_check_comment_and_blank_file_is_clean(capsys, tmp_path):
    p = tmp_path / "comments.py"
    p.write_text("# only a comment\n\n# another\n")
    assert tn.check(str(p)) is None
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_format_witnesses_single_element_list():
    assert tn.format_witnesses([(4, 0, 0)]) == "at tab size 4"
