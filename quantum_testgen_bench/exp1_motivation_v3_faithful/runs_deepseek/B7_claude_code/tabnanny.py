"""Comprehensive pytest suite for the stdlib tabnanny module.

All symbols are imported from the installed tabnanny package, never from
the read-only reference source.
"""

import io
import sys
import tokenize

import pytest

import tabnanny


@pytest.fixture(autouse=True)
def _restore_module_state():
    verbose, filename_only = tabnanny.verbose, tabnanny.filename_only
    yield
    tabnanny.verbose = verbose
    tabnanny.filename_only = filename_only


def ws(raw):
    return tabnanny.Whitespace(raw)


def tokens_of(source):
    return list(tokenize.generate_tokens(io.StringIO(source).readline))


NEWLINE = tokenize.NEWLINE
INDENT = tokenize.INDENT
NAME = tokenize.NAME


def newline_tok(lineno, line="\n"):
    return (NEWLINE, "\n", (lineno, 0), (lineno, 1), line)


def indent_tok(lineno, raw, line=None):
    if line is None:
        line = raw + "x\n"
    return (INDENT, raw, (lineno, 0), (lineno, len(raw)), line)


def name_tok(lineno, text, line):
    return (NAME, text, (lineno, len(line) - len(line.lstrip()) ),
            (lineno, len(line) - len(line.lstrip()) + len(text)), line)


def check_source(source, tmp_path, name="sample.py"):
    path = tmp_path / name
    path.write_text(source)
    tabnanny.check(str(path))
    return str(path)


class TestModuleMetadata:
    def test_version_is_string(self):
        assert isinstance(tabnanny.__version__, str)

    def test_all_exports(self):
        assert set(tabnanny.__all__) == {"check", "NannyNag", "process_tokens"}

    def test_all_names_exist(self):
        for name in tabnanny.__all__:
            assert hasattr(tabnanny, name)

    def test_public_callables(self):
        assert callable(tabnanny.check)
        assert callable(tabnanny.process_tokens)
        assert callable(tabnanny.errprint)
        assert callable(tabnanny.main)
        assert callable(tabnanny.format_witnesses)

    def test_default_globals(self):
        assert tabnanny.verbose == 0
        assert tabnanny.filename_only == 0


class TestErrprint:
    def test_exits_with_status_one(self):
        with pytest.raises(SystemExit) as exc:
            tabnanny.errprint("boom")
        assert exc.value.code == 1

    def test_writes_message_to_stderr(self, capsys):
        with pytest.raises(SystemExit):
            tabnanny.errprint("hello", "world")
        out, err = capsys.readouterr()
        assert err == "hello world\n"
        assert out == ""

    def test_converts_args_with_str(self, capsys):
        with pytest.raises(SystemExit):
            tabnanny.errprint(1, 2.5, None)
        _, err = capsys.readouterr()
        assert err == "1 2.5 None\n"

    def test_no_args_writes_blank_line(self, capsys):
        with pytest.raises(SystemExit):
            tabnanny.errprint()
        _, err = capsys.readouterr()
        assert err == "\n"


class TestNannyNag:
    def test_attributes_and_getters(self):
        nag = tabnanny.NannyNag(3, "msg", "    line")
        assert nag.get_lineno() == 3
        assert nag.get_msg() == "msg"
        assert nag.get_line() == "    line"
        assert nag.lineno == 3
        assert nag.msg == "msg"
        assert nag.line == "    line"

    def test_is_exception_subclass(self):
        assert issubclass(tabnanny.NannyNag, Exception)
        assert isinstance(tabnanny.NannyNag(1, "m", "l"), Exception)

    def test_can_be_raised_and_caught(self):
        with pytest.raises(tabnanny.NannyNag) as exc:
            raise tabnanny.NannyNag(7, "bad", "\t")
        assert exc.value.get_lineno() == 7
        assert exc.value.get_msg() == "bad"
        assert exc.value.get_line() == "\t"

    def test_str_is_str(self):
        assert isinstance(str(tabnanny.NannyNag(1, "m", "l")), str)


class TestWhitespaceConstruction:
    def test_class_char_constants(self):
        assert tabnanny.Whitespace.S == " "
        assert tabnanny.Whitespace.T == "\t"

    @pytest.mark.parametrize(
        "raw,n,nt,norm,is_simple",
        [
            ("", 0, 0, ((), 0), True),
            (" ", 1, 0, ((), 1), True),
            ("   ", 3, 0, ((), 3), True),
            ("\t", 1, 1, ((1,), 0), True),
            ("\t\t", 2, 2, ((2,), 0), True),
            ("\t ", 2, 1, ((1,), 1), True),
            ("\t \t", 3, 2, ((1, 1), 0), False),
            (" \t", 2, 1, ((0, 1), 0), False),
            ("  \t", 3, 1, ((0, 0, 1), 0), False),
            ("\t  ", 3, 1, ((1,), 2), True),
        ],
    )
    def test_norm_and_flags(self, raw, n, nt, norm, is_simple):
        w = ws(raw)
        assert w.raw == raw
        assert w.n == n
        assert w.nt == nt
        assert w.norm == norm
        assert w.is_simple is is_simple

    def test_stops_at_first_non_whitespace(self):
        w = ws("  \tx  y")
        assert w.raw == "  \tx  y"
        assert w.n == 3
        assert w.nt == 1
        assert w.norm == ((0, 0, 1), 0)

    def test_leading_only_ignores_trailing_text(self):
        assert ws("   let").norm == ((), 3)
        assert ws("\t\t#").norm == ((2,), 0)


class TestWhitespaceLongestRun:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", 0),
            (" ", 1),
            ("    ", 4),
            ("\t", 0),
            ("\t\t", 0),
            ("\t ", 1),
            ("\t    ", 4),
            (" \t", 1),
            ("  \t", 2),
            ("\t \t", 1),
        ],
    )
    def test_longest_run_of_spaces(self, raw, expected):
        assert ws(raw).longest_run_of_spaces() == expected


class TestWhitespaceIndentLevel:
    @pytest.mark.parametrize(
        "raw,tsize,expected",
        [
            ("", 1, 0),
            ("", 8, 0),
            (" ", 4, 1),
            ("    ", 4, 4),
            ("\t", 1, 1),
            ("\t", 4, 4),
            ("\t", 8, 8),
            ("\t\t", 8, 16),
            ("\t ", 8, 9),
            ("\t    ", 4, 8),
        ],
    )
    def test_indent_level_values(self, raw, tsize, expected):
        assert ws(raw).indent_level(tsize) == expected

    def test_zero_tabsize_on_empty_whitespace(self):
        assert ws("").indent_level(0) == 0

    def test_nonempty_whitespace_with_zero_tabsize_raises(self):
        # indent_level does i // tabsize, so tabsize == 0 divides by zero.
        with pytest.raises(ZeroDivisionError):
            ws("\t").indent_level(0)

    def test_monotonic_in_simple_tabs(self):
        levels = [ws("\t" * k).indent_level(4) for k in range(5)]
        assert levels == [0, 4, 8, 12, 16]


class TestWhitespaceEqual:
    def test_equal_identical(self):
        assert ws("    ").equal(ws("    "))
        assert ws("\t\t").equal(ws("\t\t"))
        assert ws("").equal(ws(""))

    def test_equal_symmetric(self):
        a, b = ws("\t "), ws("\t ")
        assert a.equal(b) and b.equal(a)

    def test_not_equal_space_vs_tab(self):
        assert not ws("    ").equal(ws("\t"))

    def test_equal_iff_same_norm(self):
        pairs = [
            ("", ""), ("  ", "  "), ("\t", "\t"),
            (" \t", " \t"), ("\t  ", "\t  "),
        ]
        for x, y in pairs:
            a, b = ws(x), ws(y)
            assert a.equal(b) == (a.norm == b.norm)

    def test_equal_implies_same_indent_level(self):
        for raw in ["", " ", "\t", "\t ", "  \t", "\t\t  "]:
            for tsize in range(1, 9):
                a, b = ws(raw), ws(raw)
                assert a.indent_level(tsize) == b.indent_level(tsize)


class TestWhitespaceNotEqualWitness:
    def test_witness_non_empty_when_not_equal(self):
        a = ws(" \t")
        b = ws("\t ")
        assert not a.equal(b)
        witness = a.not_equal_witness(b)
        assert isinstance(witness, list)
        assert witness
        for ts, i1, i2 in witness:
            assert isinstance(ts, int)
            assert i1 == a.indent_level(ts)
            assert i2 == b.indent_level(ts)
            assert i1 != i2

    def test_witness_empty_when_equal(self):
        a, b = ws("\t\t"), ws("\t\t")
        assert a.equal(b)
        assert a.not_equal_witness(b) == []

    def test_witness_each_entry_disagrees(self):
        a, b = ws("    "), ws("\t")
        assert not a.equal(b)
        for ts, i1, i2 in a.not_equal_witness(b):
            assert i1 != i2


class TestWhitespaceLess:
    def test_empty_less_space(self):
        assert ws("").less(ws(" "))
        assert not ws(" ").less(ws(""))

    def test_requires_strictly_shorter(self):
        assert not ws("  ").less(ws("  "))

    def test_simple_tabs(self):
        assert ws("\t").less(ws("\t\t"))
        assert not ws("\t\t").less(ws("\t"))

    def test_simple_spaces(self):
        assert ws(" ").less(ws("    "))
        assert not ws("    ").less(ws(" "))

    def test_space_vs_tab_simple(self):
        # both are "simple" (single tab-run then space-run) so the fast path
        # compares tab counts; equal tab counts mean neither is less.
        assert not ws("    ").less(ws("\t"))
        assert not ws("\t").less(ws("    "))
        assert ws("\t").less(ws("\t    "))
        assert ws(" ").less(ws("\t "))

    def test_mixed_comparison_general_branch(self):
        a = ws(" \t")
        b = ws("  \t ")
        assert a.less(b) is True

    def test_less_is_antisymmetric(self):
        samples = ["", " ", "\t", "  ", "\t\t", "\t ", " \t", "  \t", "\t  "]
        for x in samples:
            for y in samples:
                a, b = ws(x), ws(y)
                assert not (a.less(b) and b.less(a))

    def test_less_reflexive_false(self):
        for raw in ["", " ", "\t", " \t", "\t  "]:
            assert not ws(raw).less(ws(raw))

    def test_less_implies_indent_level_ordering(self):
        a, b = ws(" \t"), ws("  \t ")
        assert a.less(b)
        span = a.longest_run_of_spaces() + b.longest_run_of_spaces() + 3
        for tsize in range(1, span):
            assert a.indent_level(tsize) < b.indent_level(tsize)


class TestWhitespaceNotLessWitness:
    def test_witness_when_not_less(self):
        a, b = ws("    "), ws("\t")
        assert not a.less(b)
        witness = a.not_less_witness(b)
        assert witness
        for ts, i1, i2 in witness:
            assert i1 == a.indent_level(ts)
            assert i2 == b.indent_level(ts)
            assert i1 >= i2

    def test_equal_is_not_less(self):
        a, b = ws("\t\t"), ws("\t\t")
        assert not a.less(b)
        assert a.not_less_witness(b)
        for ts, i1, i2 in a.not_less_witness(b):
            assert i1 == i2

    def test_witness_entries_hold(self):
        a, b = ws("  "), ws(" ")
        assert not a.less(b)
        for ts, i1, i2 in a.not_less_witness(b):
            assert i1 >= i2


class TestFormatWitnesses:
    def test_single(self):
        assert tabnanny.format_witnesses([(1, 2, 3)]) == "at tab size 1"

    def test_multiple(self):
        w = [(1, 0, 1), (2, 0, 2), (4, 0, 4)]
        assert tabnanny.format_witnesses(w) == "at tab sizes 1, 2, 4"

    def test_empty(self):
        assert tabnanny.format_witnesses([]) == "at tab size "

    def test_two(self):
        assert tabnanny.format_witnesses([(2, 0, 1), (3, 2, 1)]) == "at tab sizes 2, 3"


class TestProcessTokens:
    def test_clean_source_no_raise(self):
        tabnanny.process_tokens(tokens_of("def f():\n    return 1\n"))

    def test_empty_source_no_raise(self):
        tabnanny.process_tokens(tokens_of(""))

    def test_comment_only(self):
        tabnanny.process_tokens(tokens_of("# just a comment\n"))

    def test_consistent_tabs(self):
        tabnanny.process_tokens(tokens_of("def f():\n\treturn 1\n"))

    def test_indent_not_greater_raises_nanny_nag(self):
        # Two consecutive INDENTs with the same width: the second indent is
        # not strictly greater than the first -> "indent not greater".
        toks = [
            newline_tok(1),
            indent_tok(2, "    ", "    a = 1\n"),
            newline_tok(2),
            indent_tok(3, "    ", "    b = 2\n"),
        ]
        with pytest.raises(tabnanny.NannyNag) as exc:
            tabnanny.process_tokens(iter(toks))
        nag = exc.value
        assert nag.get_lineno() == 3
        assert nag.get_msg().startswith("indent not greater")
        assert nag.get_line() == "    b = 2\n"

    def test_indent_not_equal_raises_nanny_nag(self):
        # A real statement follows a NEWLINE but its leading whitespace does
        # not match the seeded empty indentation -> "indent not equal".
        toks = [
            newline_tok(1),
            name_tok(2, "x", "  x = 1\n"),
        ]
        with pytest.raises(tabnanny.NannyNag) as exc:
            tabnanny.process_tokens(iter(toks))
        nag = exc.value
        assert nag.get_lineno() == 2
        assert nag.get_msg().startswith("indent not equal")
        assert nag.get_line() == "  x = 1\n"

    def test_tab_error_is_converted_to_nanny_nag(self):
        # A TabError raised mid-stream is wrapped into a NannyNag.
        class FakeTabError(TabError):
            def __init__(self):
                super().__init__("boom")
                self.lineno = 5
                self.msg = "boom msg"
                self.text = "  bad line\n"

        def gen():
            yield newline_tok(1)
            raise FakeTabError()

        with pytest.raises(tabnanny.NannyNag) as exc:
            tabnanny.process_tokens(gen())
        nag = exc.value
        assert nag.get_lineno() == 5
        assert nag.get_msg() == "boom msg"
        assert nag.get_line() == "  bad line\n"

    def test_returns_none_on_success(self):
        assert tabnanny.process_tokens(tokens_of("x = 1\n")) is None

    def test_dedent_back_to_base_ok(self):
        src = (
            "def f():\n"
            "    if 1:\n"
            "        x = 1\n"
            "    return x\n"
            "y = 2\n"
        )
        tabnanny.process_tokens(tokens_of(src))

    def test_tab_then_space_indent_not_greater_synthetic(self):
        # base "" -> INDENT "\t" (one tab), then INDENT " " (one space).
        # A single space is not greater than a single tab under all tab
        # sizes, so process_tokens must complain.
        toks = [
            newline_tok(1),
            indent_tok(2, "\t", "\tx = 1\n"),
            newline_tok(2),
            indent_tok(3, " ", " y = 2\n"),
        ]
        with pytest.raises(tabnanny.NannyNag):
            tabnanny.process_tokens(iter(toks))

    def test_blank_lines_and_comments_are_junk(self):
        tabnanny.process_tokens(tokens_of("x = 1\n\n# comment\n\ny = 2\n"))


class TestCheckFiles:
    def test_clean_file_no_output(self, tmp_path, capsys):
        check_source("def f():\n    return 1\n", tmp_path)
        out, err = capsys.readouterr()
        assert out == ""
        assert err == ""

    def test_ambiguous_file_reports_lineno_and_line(self, tmp_path, capsys):
        check_source("if 1:\n    x = 1\n\ty = 2\n", tmp_path)
        out, err = capsys.readouterr()
        assert out != ""
        assert "3" in out
        assert repr("\ty = 2") in out

    def test_filename_only_mode(self, tmp_path, capsys):
        tabnanny.filename_only = 1
        path = check_source("if 1:\n    x = 1\n\ty = 2\n", tmp_path)
        out, _ = capsys.readouterr()
        assert out.strip() == path
        assert "\t" not in out

    def test_filename_with_space_quoted(self, tmp_path, capsys):
        check_source("if 1:\n    x = 1\n\ty = 2\n", tmp_path, name="my file.py")
        out, _ = capsys.readouterr()
        assert out.startswith(chr(34))
        assert "my file.py" in out

    def test_verbose_output_clean(self, tmp_path, capsys):
        tabnanny.verbose = 1
        check_source("x = 1\n", tmp_path)
        out, _ = capsys.readouterr()
        assert "Clean bill of health" in out

    def test_verbose_output_ambiguous(self, tmp_path, capsys):
        tabnanny.verbose = 1
        check_source("if 1:\n    x = 1\n\ty = 2\n", tmp_path)
        out, _ = capsys.readouterr()
        assert "trouble in tab city" in out
        assert "offending line" in out

    def test_verbose_gt_one_prints_checking(self, tmp_path, capsys):
        tabnanny.verbose = 2
        check_source("x = 1\n", tmp_path)
        out, _ = capsys.readouterr()
        assert "checking" in out

    def test_missing_file_exits(self, tmp_path, capsys):
        missing = str(tmp_path / "does_not_exist.py")
        with pytest.raises(SystemExit) as exc:
            tabnanny.check(missing)
        assert exc.value.code == 1
        _, err = capsys.readouterr()
        assert "I/O Error" in err

    def test_token_error_exits(self, tmp_path, capsys):
        path = tmp_path / "tokens.py"
        path.write_text("x = (1, 2\n")
        with pytest.raises(SystemExit) as exc:
            tabnanny.check(str(path))
        assert exc.value.code == 1
        _, err = capsys.readouterr()
        assert "Token Error" in err

    def test_indentation_error_exits(self, tmp_path, capsys):
        # An unindent that matches no outer level is an IndentationError.
        path = tmp_path / "bad.py"
        path.write_text("if 1:\n    x = 1\n  y = 2\n")
        with pytest.raises(SystemExit) as exc:
            tabnanny.check(str(path))
        assert exc.value.code == 1
        _, err = capsys.readouterr()
        assert "Indentation Error" in err

    def test_encoding_declaration_is_supported(self, tmp_path, capsys):
        path = tmp_path / "enc.py"
        data = "# -*- coding: latin-1 -*-\nx = " + chr(39) + "#\xe9" + chr(39) + "\n"
        path.write_bytes(data.encode("latin-1"))
        tabnanny.check(str(path))
        out, err = capsys.readouterr()
        assert out == ""
        assert err == ""


class TestCheckDirectories:
    def test_directory_recurses_into_py_files(self, tmp_path, capsys):
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "a.py").write_text("x = 1\n")
        (sub / "b.py").write_text("if 1:\n    x = 1\n\ty = 2\n")
        tabnanny.check(str(tmp_path))
        out, _ = capsys.readouterr()
        assert "b.py" in out

    def test_directory_ignores_non_py_files(self, tmp_path, capsys):
        (tmp_path / "notes.txt").write_text("if 1:\n    x = 1\n\ty = 2\n")
        (tmp_path / "ok.py").write_text("x = 1\n")
        tabnanny.check(str(tmp_path))
        out, err = capsys.readouterr()
        assert out == ""
        assert err == ""

    def test_empty_directory(self, tmp_path, capsys):
        tabnanny.check(str(tmp_path))
        out, err = capsys.readouterr()
        assert out == "" and err == ""

    def test_verbose_lists_directory(self, tmp_path, capsys):
        tabnanny.verbose = 1
        (tmp_path / "x.py").write_text("x = 1\n")
        tabnanny.check(str(tmp_path))
        out, _ = capsys.readouterr()
        assert "listing directory" in out


class TestMain:
    def test_usage_error_when_no_args(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["tabnanny"])
        with pytest.raises(SystemExit) as exc:
            tabnanny.main()
        assert exc.value.code == 1
        _, err = capsys.readouterr()
        assert "Usage:" in err

    def test_bad_option(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["tabnanny", "-z"])
        with pytest.raises(SystemExit):
            tabnanny.main()
        _, err = capsys.readouterr()
        assert err != ""

    def test_check_clean_file(self, monkeypatch, tmp_path, capsys):
        path = tmp_path / "ok.py"
        path.write_text("x = 1\n")
        monkeypatch.setattr(sys, "argv", ["tabnanny", str(path)])
        tabnanny.main()
        out, err = capsys.readouterr()
        assert out == "" and err == ""

    def test_quiet_flag_sets_filename_only(self, monkeypatch, tmp_path):
        path = tmp_path / "ok.py"
        path.write_text("x = 1\n")
        monkeypatch.setattr(sys, "argv", ["tabnanny", "-q", str(path)])
        tabnanny.main()
        assert tabnanny.filename_only == 1

    def test_verbose_flag_sets_verbose(self, monkeypatch, tmp_path, capsys):
        path = tmp_path / "ok.py"
        path.write_text("x = 1\n")
        monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", str(path)])
        tabnanny.main()
        assert tabnanny.verbose == 1
        out, _ = capsys.readouterr()
        assert "Clean bill of health" in out

    def test_multiple_files(self, monkeypatch, tmp_path, capsys):
        good = tmp_path / "good.py"
        good.write_text("x = 1\n")
        bad = tmp_path / "bad.py"
        bad.write_text("if 1:\n    x = 1\n\ty = 2\n")
        monkeypatch.setattr(sys, "argv", ["tabnanny", str(good), str(bad)])
        tabnanny.main()
        out, _ = capsys.readouterr()
        assert "bad.py" in out
