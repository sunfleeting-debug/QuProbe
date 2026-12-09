"""Deterministic pytest suite for the standard-library ``tabnanny`` module.

Everything is imported from the *installed* ``tabnanny`` package (never from
``target_source_readonly``).  Tests are fast, self-contained and use ``tmp_path``
for any filesystem work.
"""

import itertools
import os
import sys
import tokenize

import pytest

import tabnanny


HAS_SYMLINK = hasattr(os, "symlink")


# --------------------------------------------------------------------------
# helpers / fixtures
# --------------------------------------------------------------------------

#: Whitespace strings used for exhaustive behavioural checks.
WS_STRINGS = [
    "".join(prod)
    for repeat in range(7)
    for prod in itertools.product(" \t", repeat=repeat)
]


@pytest.fixture(autouse=True)
def _reset_module_globals(monkeypatch):
    """Keep the process-global switches pristine for every test."""
    monkeypatch.setattr(tabnanny, "verbose", 0)
    monkeypatch.setattr(tabnanny, "filename_only", 0)
    yield


def make_token(type_, string, start=(1, 0), end=None, line=""):
    if end is None:
        end = (start[0], start[1] + len(string))
    return (type_, string, start, end, line)


def write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return str(path)


def manual_longest_space_run(text):
    best = run = 0
    for ch in text:
        if ch == " ":
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


# Sources with well-understood tabnanny behaviour.
CLEAN_SRC = "x = 1\n"
EMPTY_SRC = ""
COMMENT_ONLY_SRC = "# just a comment"
# tokenize itself raises TabError -> process_tokens converts it to NannyNag.
NAG_TOKENIZER_SRC = "if 1:\n\tx = 1\n        y = 2\n"
# tabnanny's own "indent not greater" branch (tokenize accepts this file).
NAG_NOT_GREATER_SRC = "if 1:\n\tif 2:\n        \tpass\n"
TOKEN_ERROR_SRC = "x = (1,\n"
INDENT_ERROR_SRC = "if 1:\n    pass\n  pass\n"


# --------------------------------------------------------------------------
# module surface
# --------------------------------------------------------------------------

def test_module_metadata():
    assert tabnanny.__version__ == "6"
    assert tabnanny.__all__ == ["check", "NannyNag", "process_tokens"]


@pytest.mark.parametrize(
    "name",
    ["check", "main", "errprint", "process_tokens", "_process_tokens",
     "NannyNag", "Whitespace", "format_witnesses", "verbose", "filename_only"],
)
def test_module_public_names_exist(name):
    assert hasattr(tabnanny, name)


def test_nanny_nag_is_exception_subclass():
    assert issubclass(tabnanny.NannyNag, Exception)


def test_all_exported_names_are_present():
    assert all(hasattr(tabnanny, name) for name in tabnanny.__all__)


# --------------------------------------------------------------------------
# NannyNag
# --------------------------------------------------------------------------

def test_nanny_nag_stores_and_exposes_values():
    nag = tabnanny.NannyNag(7, "some message", "    bad line\n")
    assert nag.lineno == 7
    assert nag.msg == "some message"
    assert nag.line == "    bad line\n"
    assert nag.get_lineno() == 7
    assert nag.get_msg() == "some message"
    assert nag.get_line() == "    bad line\n"


def test_nanny_nag_accepts_arbitrary_objects():
    marker = object()
    nag = tabnanny.NannyNag(None, marker, None)
    assert nag.get_lineno() is None
    assert nag.get_msg() is marker
    assert nag.get_line() is None


def test_nanny_nag_args_tuple_matches_constructor():
    nag = tabnanny.NannyNag(1, "m", "l")
    assert nag.args == (1, "m", "l")


# --------------------------------------------------------------------------
# Whitespace: construction
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, n, nt, norm, is_simple, longest",
    [
        ("", 0, 0, ((), 0), True, 0),
        ("x", 0, 0, ((), 0), True, 0),
        ("\t", 1, 1, ((1,), 0), True, 0),
        ("    ", 4, 0, ((), 4), True, 4),
        ("  x", 2, 0, ((), 2), True, 2),
        (" \t", 2, 1, ((0, 1), 0), False, 1),
        (" \t ", 3, 1, ((0, 1), 1), False, 1),
        ("\t  ", 3, 1, ((1,), 2), True, 2),
        ("        \t", 9, 1, ((0, 0, 0, 0, 0, 0, 0, 0, 1), 0), False, 8),
        (" \t\t ", 4, 2, ((1, 1), 1), False, 1),
    ],
)
def test_whitespace_fields(raw, n, nt, norm, is_simple, longest):
    ws = tabnanny.Whitespace(raw)
    assert ws.raw == raw
    assert ws.n == n
    assert ws.nt == nt
    assert ws.norm == norm
    assert ws.is_simple is is_simple
    assert ws.longest_run_of_spaces() == longest


def test_whitespace_stops_at_first_non_whitespace():
    ws = tabnanny.Whitespace("  \t xyz\t  ")
    assert ws.raw == "  \t xyz\t  "
    assert ws.n == 4
    assert ws.nt == 1
    assert ws.norm == ((0, 0, 1), 1)


@pytest.mark.parametrize("raw", WS_STRINGS)
def test_whitespace_prefix_is_whitespace(raw):
    ws = tabnanny.Whitespace(raw)
    assert set(raw[: ws.n]) <= {" ", "\t"}
    assert ws.n == len(raw[: ws.n])
    if ws.n < len(raw):
        assert raw[ws.n] not in " \t"


@pytest.mark.parametrize("raw", WS_STRINGS)
def test_whitespace_internal_invariants(raw):
    ws = tabnanny.Whitespace(raw)
    prefix = raw[: ws.n]
    assert ws.nt == prefix.count("\t")
    assert ws.longest_run_of_spaces() == manual_longest_space_run(prefix)
    # indent_level(1) is exactly the number of leading whitespace characters.
    assert ws.indent_level(1) == ws.n
    # norm's trailing component is the number of trailing spaces.
    assert ws.norm[1] == len(prefix) - len(prefix.rstrip(" "))
    # is_simple <=> no tab was preceded by a space (or no tabs at all).
    assert ws.is_simple == (len(ws.norm[0]) <= 1)


# --------------------------------------------------------------------------
# Whitespace: indent_level
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw", WS_STRINGS)
def test_indent_level_equals_n_for_tabsize_one(raw):
    assert tabnanny.Whitespace(raw).indent_level(1) == tabnanny.Whitespace(raw).n


@pytest.mark.parametrize(
    "raw, tabsize, expected",
    [
        ("", 8, 0),
        ("\t", 1, 1),
        ("\t", 4, 4),
        ("\t", 8, 8),
        ("    ", 8, 4),
        ("        \t", 8, 16),
        ("        \t", 4, 12),
        ("        \t", 9, 9),
        (" \t", 8, 8),
        (" \t ", 8, 9),
        ("\t  ", 8, 10),
        ("\t\t", 4, 8),
        (" \t\t ", 8, 17),
    ],
)
def test_indent_level_values(raw, tabsize, expected):
    assert tabnanny.Whitespace(raw).indent_level(tabsize) == expected


def test_indent_level_monotonic_in_tabsize_for_tabs():
    ws = tabnanny.Whitespace("\t")
    levels = [ws.indent_level(ts) for ts in range(1, 20)]
    assert levels == list(range(1, 20))


def test_indent_level_ignores_non_whitespace_run_beyond_tabsize():
    # count[i] only contributes for i >= tabsize.
    ws = tabnanny.Whitespace("   \t")
    assert ws.indent_level(8) == 8          # 3 + 8 - ... -> one tab, no extra
    assert ws.indent_level(2) == 2 * (3 // 2 * 1 + 1)


# --------------------------------------------------------------------------
# Whitespace: equal / not_equal_witness
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a, b, equal",
    [
        ("", "", True),
        ("", "x", True),
        ("    ", "", False),
        ("\t", "        ", False),
        ("\t", "\t", True),
        (" \t", "\t", False),
        ("        \t", "\t\t", False),
        ("        \t", "        \t", True),
    ],
)
def test_equal_matches_norm(a, b, equal):
    wa, wb = tabnanny.Whitespace(a), tabnanny.Whitespace(b)
    assert wa.equal(wb) is equal
    assert wa.equal(wb) == (wa.norm == wb.norm)


def test_not_equal_witness_empty_when_equal():
    a = tabnanny.Whitespace("  \t")
    b = tabnanny.Whitespace("  \t")
    assert a.not_equal_witness(b) == []


def test_not_equal_witness_reports_tab_and_spaces():
    a = tabnanny.Whitespace("\t")
    b = tabnanny.Whitespace("        ")
    witnesses = a.not_equal_witness(b)
    assert witnesses
    for ts, i1, i2 in witnesses:
        assert ts >= 1
        assert i1 == a.indent_level(ts)
        assert i2 == b.indent_level(ts)
        assert i1 != i2


def test_not_equal_witness_between_nested_unambiguous_indents():
    # 4 spaces vs. 8 spaces are "equal" at no tab size, witness at every size.
    a = tabnanny.Whitespace("    ")
    b = tabnanny.Whitespace("        ")
    witnesses = a.not_equal_witness(b)
    assert all(tup[1] == 4 and tup[2] == 8 for tup in witnesses)
    assert [tup[0] for tup in witnesses] == list(range(1, 10))


# --------------------------------------------------------------------------
# Whitespace: less / not_less_witness
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a, b, less",
    [
        ("", "\t", True),
        ("", "    ", True),
        ("\t", "", False),
        ("\t", " \t", False),
        ("    ", "        ", True),
        ("\t\t", "\t", False),
        ("\t", "\t\t", True),
        (" \t", "\t", False),
        ("\t", "        \t", False),
    ],
)
def test_less_basic_cases(a, b, less):
    assert tabnanny.Whitespace(a).less(tabnanny.Whitespace(b)) is less


def test_less_requires_fewer_leading_whitespace_chars():
    a, b = tabnanny.Whitespace("\t\t"), tabnanny.Whitespace(" ")
    assert a.n > b.n
    assert not a.less(b)


def test_less_simple_case_rule():
    # For (T*)(S*) forms: M.less(N) iff len(M) < len(N) and nt(M) <= nt(N).
    for a_raw in WS_STRINGS:
        a = tabnanny.Whitespace(a_raw)
        if not a.is_simple:
            continue
        for b_raw in WS_STRINGS:
            b = tabnanny.Whitespace(b_raw)
            if not b.is_simple:
                continue
            expected = a.n < b.n and a.nt <= b.nt
            assert a.less(b) is expected


def test_less_is_irreflexive():
    for raw in WS_STRINGS:
        ws = tabnanny.Whitespace(raw)
        assert not ws.less(ws)


def test_less_is_asymmetric():
    for a_raw in WS_STRINGS:
        a = tabnanny.Whitespace(a_raw)
        for b_raw in WS_STRINGS:
            b = tabnanny.Whitespace(b_raw)
            assert not (a.less(b) and b.less(a))


def test_not_less_witness_empty_when_less():
    a = tabnanny.Whitespace("    ")
    b = tabnanny.Whitespace("        ")
    assert a.less(b)
    assert a.not_less_witness(b) == []


def test_not_less_witness_contents():
    a = tabnanny.Whitespace("        ")
    b = tabnanny.Whitespace("    ")
    witnesses = a.not_less_witness(b)
    assert witnesses
    for ts, i1, i2 in witnesses:
        assert i1 == a.indent_level(ts)
        assert i2 == b.indent_level(ts)
        assert i1 >= i2


def test_not_less_witness_equal_objects():
    a = tabnanny.Whitespace(" \t")
    witnesses = a.not_less_witness(tabnanny.Whitespace(" \t"))
    assert all(i1 == i2 for _, i1, i2 in witnesses)


# --------------------------------------------------------------------------
# Whitespace: exhaustive cross-product consistency
# --------------------------------------------------------------------------

def test_whitespace_cross_product_consistency():
    ts_range = range(1, 25)
    for a_raw in WS_STRINGS:
        a = tabnanny.Whitespace(a_raw)
        for b_raw in WS_STRINGS:
            b = tabnanny.Whitespace(b_raw)

            # equal() agrees with actual indent levels for every tab size.
            reference_equal = all(
                a.indent_level(ts) == b.indent_level(ts) for ts in ts_range
            )
            assert a.equal(b) is reference_equal
            # equal() is symmetric.
            assert a.equal(b) == b.equal(a)

            # A non-equal pair always has at least one witnessing tab size,
            # and every witness is truthful.
            if not a.equal(b):
                witnesses = a.not_equal_witness(b)
                assert witnesses
                for ts, i1, i2 in witnesses:
                    assert i1 == a.indent_level(ts)
                    assert i2 == b.indent_level(ts)
                    assert i1 != i2

            # less() agrees with the "indent strictly smaller at every size"
            # definition, and implies strictly fewer leading characters.
            reference_less = all(
                a.indent_level(ts) < b.indent_level(ts) for ts in ts_range
            )
            assert a.less(b) is reference_less
            if a.less(b):
                assert a.n < b.n

            # Whenever less() is false a truthful witness must exist.
            if not a.less(b):
                witnesses = a.not_less_witness(b)
                assert witnesses
                for ts, i1, i2 in witnesses:
                    assert i1 == a.indent_level(ts)
                    assert i2 == b.indent_level(ts)
                    assert i1 >= i2


def test_less_transitive_on_small_samples():
    sample = [tabnanny.Whitespace(r) for r in
              ["", " ", "  ", "\t", "\t\t", " \t", "    ", "        ", "\t  "]]
    for a in sample:
        for b in sample:
            for c in sample:
                if a.less(b) and b.less(c):
                    assert a.less(c)


# --------------------------------------------------------------------------
# format_witnesses
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "witnesses, expected",
    [
        ([], "at tab size "),
        ([(1, 0, 0)], "at tab size 1"),
        ([(8, 0, 1)], "at tab size 8"),
        ([(1, 0, 0), (4, 0, 3)], "at tab sizes 1, 4"),
        ([(1, 0, 0), (2, 0, 1), (9, 9, 9)], "at tab sizes 1, 2, 9"),
    ],
)
def test_format_witnesses(witnesses, expected):
    assert tabnanny.format_witnesses(witnesses) == expected


def test_format_witnesses_uses_only_first_element():
    assert tabnanny.format_witnesses([(3, 99, 100)]) == "at tab size 3"


def test_format_witnesses_requires_sized_iterable():
    # The implementation calls len(w) on the raw argument.
    with pytest.raises(TypeError):
        tabnanny.format_witnesses(iter([(1, 0, 0)]))


def test_format_witnesses_accepts_tuple():
    assert tabnanny.format_witnesses(((2, 1, 0),)) == "at tab size 2"


# --------------------------------------------------------------------------
# process_tokens / _process_tokens with hand-built token streams
# --------------------------------------------------------------------------

def test_process_tokens_clean_stream_returns_none():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="x = 1\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 2\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 2\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 5), line="\tx = 2\n"),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_indent_not_greater_branch():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tif 2:\n"),
        make_token(tokenize.NAME, "if", (2, 1), line="\tif 2:\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tif 2:\n"),
        make_token(tokenize.INDENT, "        \t", (3, 0), line="        \tpass\n"),
    ]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(tokens))
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_line() == "        \tpass\n"
    assert nag.get_msg() == "indent not greater e.g. at tab size 9"


def test_process_tokens_indent_not_equal_branch():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 1\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tx = 1\n"),
        make_token(tokenize.NAME, "y", (3, 8), line="        y = 1\n"),
    ]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(tokens))
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_line() == "        y = 1\n"
    assert nag.get_msg() == (
        "indent not equal e.g. at tab sizes 1, 2, 3, 4, 5, 6, 7, 9"
    )


def test_process_tokens_matching_indent_is_accepted():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 1\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tx = 1\n"),
        make_token(tokenize.NAME, "y", (3, 1), line="\ty = 2\n"),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_skips_comment_and_nl_junk():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 1\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tx = 1\n"),
        make_token(tokenize.COMMENT, "# weird", (3, 11), line="           # weird\n"),
        make_token(tokenize.NL, "\n", (3, 21), line="           # weird\n"),
        make_token(tokenize.NAME, "y", (4, 1), line="\ty = 2\n"),
        make_token(tokenize.NEWLINE, "\n", (4, 6), line="\ty = 2\n"),
        make_token(tokenize.DEDENT, "", (5, 0), line="w = 3\n"),
        make_token(tokenize.NAME, "w", (5, 0), line="w = 3\n"),
        make_token(tokenize.ENDMARKER, "", (6, 0), line=""),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_dedent_restores_outer_indent():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 1\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tx = 1\n"),
        make_token(tokenize.DEDENT, "", (3, 0), line="y = 2\n"),
        make_token(tokenize.NAME, "y", (3, 0), line="y = 2\n"),
        make_token(tokenize.ENDMARKER, "", (4, 0), line=""),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_dedent_then_mismatched_indent_raises():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tx = 1\n"),
        make_token(tokenize.NAME, "x", (2, 1), line="\tx = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tx = 1\n"),
        make_token(tokenize.DEDENT, "", (3, 0), line="    y = 2\n"),
        make_token(tokenize.NAME, "y", (3, 4), line="    y = 2\n"),
    ]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(tokens))
    assert excinfo.value.get_msg().startswith("indent not equal e.g. ")
    assert excinfo.value.get_lineno() == 3
    assert excinfo.value.get_line() == "    y = 2\n"


def test_process_tokens_endmarker_matches_seed():
    tokens = [
        make_token(tokenize.NEWLINE, "\n", (1, 5), line="if 1:\n"),
        make_token(tokenize.INDENT, "\t", (2, 0), line="\tpass\n"),
        make_token(tokenize.NAME, "pass", (2, 1), line="\tpass\n"),
        make_token(tokenize.NEWLINE, "\n", (2, 6), line="\tpass\n"),
        make_token(tokenize.DEDENT, "", (3, 0), line=""),
        make_token(tokenize.ENDMARKER, "", (3, 0), line=""),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_indent_as_first_token_is_accepted():
    tokens = [
        make_token(tokenize.INDENT, "  ", (1, 0), line="  x = 1\n"),
        make_token(tokenize.NAME, "x", (1, 2), line="  x = 1\n"),
        make_token(tokenize.NEWLINE, "\n", (1, 7), line="  x = 1\n"),
        make_token(tokenize.DEDENT, "", (2, 0), line=""),
        make_token(tokenize.ENDMARKER, "", (2, 0), line=""),
    ]
    assert tabnanny.process_tokens(iter(tokens)) is None


def test_process_tokens_converts_tab_error_to_nanny_nag():
    def token_stream():
        raise TabError("boom", ("fake.py", 7, 3, "offending text"))
        yield  # pragma: no cover

    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(token_stream())
    nag = excinfo.value
    assert nag.get_lineno() == 7
    assert nag.get_msg() == "boom"
    assert nag.get_line() == "offending text"


def test_process_tokens_lets_other_exceptions_propagate():
    def token_stream():
        raise ValueError("unrelated")
        yield  # pragma: no cover

    with pytest.raises(ValueError, match="unrelated"):
        tabnanny.process_tokens(token_stream())


def test_process_tokens_accepts_plain_iterator():
    assert tabnanny.process_tokens(iter([])) is None


# --------------------------------------------------------------------------
# process_tokens driven by the real tokenizer
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "source",
    [CLEAN_SRC, EMPTY_SRC, COMMENT_ONLY_SRC, "  x = 1\n", "\t x = 1\n",
     "if 1:\r\n\tx = 1\r\n", "if 1:\n\tx = 1\n\ty = 2\n"],
)
def test_process_tokens_clean_sources(source):
    import io

    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert tabnanny.process_tokens(tokens) is None


def test_process_tokens_real_tokenizer_tab_error():
    import io

    tokens = tokenize.generate_tokens(io.StringIO(NAG_TOKENIZER_SRC).readline)
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(tokens)
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_msg() == "inconsistent use of tabs and spaces in indentation"
    assert nag.get_line() == "        y = 2"


def test_process_tokens_real_tokenizer_not_greater():
    import io

    tokens = tokenize.generate_tokens(io.StringIO(NAG_NOT_GREATER_SRC).readline)
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(tokens)
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_msg() == "indent not greater e.g. at tab size 9"
    assert nag.get_line() == "        \tpass\n"


def test_process_tokens_real_tokenizer_token_error_propagates():
    import io

    tokens = tokenize.generate_tokens(io.StringIO(TOKEN_ERROR_SRC).readline)
    with pytest.raises(tokenize.TokenError):
        tabnanny.process_tokens(tokens)


def test_process_tokens_real_tokenizer_indentation_error_propagates():
    import io

    tokens = tokenize.generate_tokens(io.StringIO(INDENT_ERROR_SRC).readline)
    with pytest.raises(IndentationError):
        tabnanny.process_tokens(tokens)


# --------------------------------------------------------------------------
# errprint
# --------------------------------------------------------------------------

def test_errprint_writes_space_separated_message_and_exits(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint("first", 2, "third")
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "first 2 third\n"


def test_errprint_single_argument(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint("only")
    assert excinfo.value.code == 1
    assert capsys.readouterr().err == "only\n"


def test_errprint_no_arguments(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint()
    assert excinfo.value.code == 1
    assert capsys.readouterr().err == "\n"


# --------------------------------------------------------------------------
# check(): single files
# --------------------------------------------------------------------------

def test_check_clean_file_silent(tmp_path, capsys):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    assert tabnanny.check(path) is None
    assert capsys.readouterr().out == ""


def test_check_clean_file_verbose(tmp_path, capsys):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    tabnanny.verbose = 1
    assert tabnanny.check(path) is None
    assert capsys.readouterr().out == "%r: Clean bill of health.\n" % (path,)


def test_check_clean_file_very_verbose(tmp_path, capsys):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    tabnanny.verbose = 2
    tabnanny.check(path)
    out = capsys.readouterr().out
    assert out.startswith("checking %r ...\n" % (path,))
    assert out.endswith("%r: Clean bill of health.\n" % (path,))


def test_check_clean_empty_file_verbose(tmp_path, capsys):
    path = write(tmp_path, "empty.py", EMPTY_SRC)
    tabnanny.verbose = 1
    tabnanny.check(path)
    assert "Clean bill of health" in capsys.readouterr().out


def test_check_comment_only_file_verbose(tmp_path, capsys):
    path = write(tmp_path, "comment.py", COMMENT_ONLY_SRC)
    tabnanny.verbose = 1
    tabnanny.check(path)
    assert "Clean bill of health" in capsys.readouterr().out


def test_check_whitespace_only_file_is_clean(tmp_path, capsys):
    path = write(tmp_path, "blank.py", "   \n\t\n  \n")
    assert tabnanny.check(path) is None
    assert capsys.readouterr().out == ""


def test_check_file_with_latin1_encoding_cookie(tmp_path, capsys):
    path = tmp_path / "latin.py"
    path.write_bytes("# -*- coding: latin-1 -*-\nx = 'caf\xe9'\n".encode("latin-1"))
    assert tabnanny.check(str(path)) is None
    assert capsys.readouterr().out == ""


def test_check_nagging_file_default_output(tmp_path, capsys):
    path = write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    assert tabnanny.check(path) is None
    captured = capsys.readouterr()
    assert captured.out == "%s 3 %r\n" % (path, "        y = 2")
    assert captured.err == ""


def test_check_not_greater_file_default_output(tmp_path, capsys):
    path = write(tmp_path, "bad2.py", NAG_NOT_GREATER_SRC)
    tabnanny.check(path)
    captured = capsys.readouterr()
    assert captured.out == "%s 3 %r\n" % (path, "        \tpass\n")
    assert captured.err == ""


def test_check_nagging_file_verbose(tmp_path, capsys):
    path = write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    tabnanny.verbose = 1
    tabnanny.check(path)
    out = capsys.readouterr().out
    assert "%r: *** Line 3: trouble in tab city! ***\n" % (path,) in out
    assert "offending line: %r\n" % ("        y = 2",) in out
    assert "inconsistent use of tabs and spaces in indentation" in out


def test_check_nagging_file_verbose_two(tmp_path, capsys):
    path = write(tmp_path, "bad.py", NAG_NOT_GREATER_SRC)
    tabnanny.verbose = 2
    tabnanny.check(path)
    out = capsys.readouterr().out
    assert out.startswith("checking %r ...\n" % (path,))
    assert "trouble in tab city" in out
    assert "indent not greater e.g. at tab size 9" in out


def test_check_direct_txt_file_is_checked(tmp_path, capsys):
    # The .py filter only applies while walking directories.
    path = write(tmp_path, "bad.txt", NAG_TOKENIZER_SRC)
    tabnanny.check(path)
    assert capsys.readouterr().out == "%s 3 %r\n" % (path, "        y = 2")


def test_check_filename_only(tmp_path, capsys):
    path = write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    tabnanny.filename_only = 1
    tabnanny.check(path)
    assert capsys.readouterr().out == path + "\n"


def test_check_quotes_filename_with_space(tmp_path, capsys):
    path = write(tmp_path, "bad file.py", NAG_TOKENIZER_SRC)
    tabnanny.check(path)
    assert capsys.readouterr().out == '"%s" 3 %r\n' % (path, "        y = 2")


def test_check_filename_with_space_verbose_not_quoted(tmp_path, capsys):
    path = write(tmp_path, "bad file.py", NAG_TOKENIZER_SRC)
    tabnanny.verbose = 1
    tabnanny.check(path)
    out = capsys.readouterr().out
    assert out.startswith("%r: *** Line 3" % (path,))


def test_check_missing_file_exits(capsys, tmp_path):
    missing = str(tmp_path / "does_not_exist.py")
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check(missing)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "I/O Error" in captured.err
    assert missing in captured.err


def test_check_token_error_exits(tmp_path, capsys):
    path = write(tmp_path, "tokenerr.py", TOKEN_ERROR_SRC)
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check(path)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "Token Error" in captured.err
    assert path in captured.err


def test_check_indentation_error_exits(tmp_path, capsys):
    path = write(tmp_path, "indenterr.py", INDENT_ERROR_SRC)
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check(path)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "Indentation Error" in captured.err
    assert path in captured.err


class _FakeFile:
    def __init__(self, lines):
        self._lines = list(lines)
        self._index = 0
        self.closed = False

    def readline(self):
        if self._index >= len(self._lines):
            return ""
        line = self._lines[self._index]
        self._index += 1
        return line

    def close(self):
        self.closed = True


def test_check_closes_file_on_success(monkeypatch):
    fake = _FakeFile(["x = 1\n"])
    monkeypatch.setattr(tabnanny.tokenize, "open", lambda path: fake)
    tabnanny.check("virtual.py")
    assert fake.closed is True


def test_check_closes_file_and_reports_syntax_error(monkeypatch, capsys):
    fake = _FakeFile(["x = 1\n"])

    def explode(tokens):
        raise SyntaxError("kaboom")

    monkeypatch.setattr(tabnanny.tokenize, "open", lambda path: fake)
    monkeypatch.setattr(tabnanny, "process_tokens", explode)
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check("virtual.py")
    assert excinfo.value.code == 1
    assert fake.closed is True
    err = capsys.readouterr().err
    assert "Syntax Error" in err
    assert "virtual.py" in err


# --------------------------------------------------------------------------
# check(): directories and symlinks
# --------------------------------------------------------------------------

def test_check_directory_recurses_and_filters(tmp_path, capsys):
    write(tmp_path, "a.py", NAG_TOKENIZER_SRC)
    write(tmp_path, "sub/b.py", NAG_TOKENIZER_SRC)
    write(tmp_path, "sub/deep/c.py", CLEAN_SRC)
    write(tmp_path, "notes.txt", NAG_TOKENIZER_SRC)
    write(tmp_path, "notes.md", NAG_NOT_GREATER_SRC)

    assert tabnanny.check(str(tmp_path)) is None
    out = capsys.readouterr().out
    assert os.path.join(str(tmp_path), "a.py") in out
    assert os.path.join(str(tmp_path), "sub", "b.py") in out
    assert "notes" not in out
    assert out.count("\n") == 2


@pytest.mark.skipif(os.path.normcase("A") == "a", reason="case-insensitive FS")
def test_check_directory_ignores_uppercase_py(tmp_path, capsys):
    write(tmp_path, "upper.PY", NAG_TOKENIZER_SRC)
    tabnanny.check(str(tmp_path))
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not HAS_SYMLINK, reason="symlinks unsupported")
def test_check_directory_ignores_symlinked_subdirectory(tmp_path, capsys):
    target = tmp_path / "target"
    write(tmp_path, "target/hidden_bad.py", NAG_TOKENIZER_SRC)
    root = tmp_path / "root"
    root.mkdir()
    os.symlink(target, root / "linkdir")

    assert tabnanny.check(str(root)) is None
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not HAS_SYMLINK, reason="symlinks unsupported")
def test_check_ignores_symlinked_non_py_file(tmp_path, capsys):
    target = write(tmp_path, "real_target.py", NAG_TOKENIZER_SRC)
    root = tmp_path / "root"
    root.mkdir()
    os.symlink(target, root / "link.txt")

    tabnanny.check(str(root))
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not HAS_SYMLINK, reason="symlinks unsupported")
def test_check_follows_symlinked_py_file(tmp_path, capsys):
    target = write(tmp_path, "real_target.py", NAG_TOKENIZER_SRC)
    root = tmp_path / "root"
    root.mkdir()
    link = root / "link.py"
    os.symlink(target, link)

    tabnanny.check(str(root))
    out = capsys.readouterr().out
    assert str(link) in out
    assert " 3 " in out


@pytest.mark.skipif(not HAS_SYMLINK, reason="symlinks unsupported")
def test_check_symlinked_directory_passed_directly_exits(tmp_path, capsys):
    target = tmp_path / "target"
    write(tmp_path, "target/bad.py", NAG_TOKENIZER_SRC)
    link = tmp_path / "dirlink"
    os.symlink(target, link)

    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check(str(link))
    assert excinfo.value.code == 1
    assert "I/O Error" in capsys.readouterr().err


def test_check_directory_propagates_fatal_error(tmp_path, capsys):
    write(tmp_path, "broken.py", INDENT_ERROR_SRC)
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.check(str(tmp_path))
    assert excinfo.value.code == 1
    assert "Indentation Error" in capsys.readouterr().err


def test_check_empty_directory(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    tabnanny.check(str(empty))
    assert capsys.readouterr().out == ""


def test_check_directory_verbose_lists_directory(tmp_path, capsys):
    write(tmp_path, "clean.py", CLEAN_SRC)
    tabnanny.verbose = 1
    tabnanny.check(str(tmp_path))
    out = capsys.readouterr().out
    assert "%r: listing directory\n" % (str(tmp_path),) in out
    assert "Clean bill of health" in out


# --------------------------------------------------------------------------
# main()
# --------------------------------------------------------------------------

def test_main_checks_file_argument(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", path])
    assert tabnanny.main() is None
    assert capsys.readouterr().out == ""


def test_main_verbose_flag(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", path])
    tabnanny.main()
    assert tabnanny.verbose == 1
    assert "Clean bill of health" in capsys.readouterr().out


def test_main_filename_only_flag(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-q", path])
    tabnanny.main()
    assert tabnanny.filename_only == 1
    assert capsys.readouterr().out == path + "\n"


def test_main_combined_flags(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-qv", path])
    tabnanny.main()
    assert tabnanny.verbose == 1
    assert tabnanny.filename_only == 1
    assert "trouble in tab city" in capsys.readouterr().out


def test_main_repeated_verbose_flags(tmp_path, monkeypatch):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", "-v", path])
    tabnanny.main()
    assert tabnanny.verbose == 2


def test_main_flags_accumulate_across_calls(tmp_path, monkeypatch):
    path = write(tmp_path, "clean.py", CLEAN_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-v", "-q", path])
    tabnanny.main()
    assert (tabnanny.verbose, tabnanny.filename_only) == (1, 1)
    tabnanny.main()
    assert (tabnanny.verbose, tabnanny.filename_only) == (2, 2)


def test_main_multiple_arguments(tmp_path, monkeypatch, capsys):
    first = write(tmp_path, "one.py", NAG_TOKENIZER_SRC)
    second = write(tmp_path, "two.py", NAG_TOKENIZER_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", first, second])
    tabnanny.main()
    out = capsys.readouterr().out
    assert first in out and second in out


def test_main_directory_argument(tmp_path, monkeypatch, capsys):
    write(tmp_path, "bad.py", NAG_TOKENIZER_SRC)
    monkeypatch.setattr(sys, "argv", ["tabnanny", str(tmp_path)])
    tabnanny.main()
    assert "bad.py" in capsys.readouterr().out


def test_main_without_arguments_prints_usage(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tabnanny"])
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    # The installed implementation names the interpreter invocation.
    assert captured.err == (
        "Usage: %s -m tabnanny [-v] file_or_directory ...\n" % sys.executable
    )
    assert captured.err.startswith("Usage: ")
    assert captured.err.endswith("[-v] file_or_directory ...\n")


def test_main_bad_option_prints_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tabnanny", "-z"])
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.main()
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "not recognized" in err
    assert "-z" in err
