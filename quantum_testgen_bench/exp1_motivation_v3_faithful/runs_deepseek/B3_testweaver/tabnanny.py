# === Segment 0 ===
import pytest
from tabnanny import Whitespace

def make_ws(n=0, is_simple=True, nt=0, longest_run=0, indent_levels=None):
    """Helper to build a Whitespace-like object with controllable behavior."""
    ws = Whitespace.__new__(Whitespace)
    ws.n = n
    ws.is_simple = is_simple
    ws.nt = nt
    ws.longest_run_of_spaces = lambda: longest_run
    if indent_levels is None:
        indent_levels = {}
    ws.indent_level = lambda ts: indent_levels.get(ts, 0)
    return ws

def test_less_returns_false_when_n_greater_or_equal_s0_1():
    a = make_ws(n=5)
    b = make_ws(n=3)
    assert a.less(b) is False
    a = make_ws(n=3)
    b = make_ws(n=3)
    assert a.less(b) is False

def test_less_simple_uses_nt_s0_2():
    a = make_ws(n=1, is_simple=True, nt=2)
    b = make_ws(n=2, is_simple=True, nt=5)
    assert a.less(b) is True
    a = make_ws(n=1, is_simple=True, nt=5)
    b = make_ws(n=2, is_simple=True, nt=5)
    assert a.less(b) is True
    a = make_ws(n=1, is_simple=True, nt=6)
    b = make_ws(n=2, is_simple=True, nt=5)
    assert a.less(b) is False

def test_less_non_simple_uses_indent_levels_s0_3():
    a = make_ws(n=1, is_simple=False, longest_run=2, indent_levels={2: 1, 3: 1})
    b = make_ws(n=2, is_simple=False, longest_run=2, indent_levels={2: 2, 3: 2})
    assert a.less(b) is True

def test_less_non_simple_returns_false_when_indent_ge_s0_4():
    a = make_ws(n=1, is_simple=False, longest_run=2, indent_levels={2: 3, 3: 1})
    b = make_ws(n=2, is_simple=False, longest_run=2, indent_levels={2: 2, 3: 2})
    assert a.less(b) is False

def test_less_mixed_simple_flags_uses_indent_levels_s0_5():
    a = make_ws(n=1, is_simple=True, nt=0, longest_run=1, indent_levels={2: 1})
    b = make_ws(n=2, is_simple=False, longest_run=1, indent_levels={2: 2})
    assert a.less(b) is True
    a = make_ws(n=1, is_simple=True, nt=0, longest_run=1, indent_levels={2: 2})
    b = make_ws(n=2, is_simple=False, longest_run=1, indent_levels={2: 2})
    assert a.less(b) is False

def test_less_zero_longest_run_checks_ts_two_s0_6():
    a = make_ws(n=1, is_simple=False, longest_run=0)
    b = make_ws(n=2, is_simple=False, longest_run=0)
    assert a.less(b) is True

# === Segment 1 ===
import pytest
from tabnanny import NannyNag

def test_nanny_nag_attributes_and_getters_s1_1():
    lineno = 42
    msg = 'ambiguous indent'
    line = '    x = 1\n'
    nag = NannyNag(lineno, msg, line)
    assert nag.get_lineno() == lineno
    assert nag.get_msg() == msg
    assert nag.get_line() == line
    assert nag.lineno == lineno
    assert nag.msg == msg
    assert nag.line == line

def test_nanny_nag_is_exception_s1_2():
    nag = NannyNag(1, 'msg', 'line')
    assert isinstance(nag, Exception)

def test_nanny_nag_can_be_raised_and_caught_s1_3():
    with pytest.raises(NannyNag) as exc_info:
        raise NannyNag(7, 'bad indent', '        pass\n')
    caught = exc_info.value
    assert caught.get_lineno() == 7
    assert caught.get_msg() == 'bad indent'
    assert caught.get_line() == '        pass\n'

def test_nanny_nag_edge_cases_s1_4():
    nag = NannyNag(0, '', '')
    assert nag.get_lineno() == 0
    assert nag.get_msg() == ''
    assert nag.get_line() == ''
    nag = NannyNag(-1, 'negative', '\t')
    assert nag.get_lineno() == -1
    assert nag.get_msg() == 'negative'
    assert nag.get_line() == '\t'
    obj = object()
    nag = NannyNag(3, obj, obj)
    assert nag.get_msg() is obj
    assert nag.get_line() is obj

def test_nanny_nag_getters_are_methods_s1_5():
    nag = NannyNag(5, 'm', 'l')
    assert callable(nag.get_lineno)
    assert callable(nag.get_msg)
    assert callable(nag.get_line)

# === Segment 2 ===
import sys
import pytest
from tabnanny import errprint

def test_errprint_single_arg_s2_1(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint('hello')
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'hello\n'
    assert captured.out == ''

def test_errprint_multiple_args_s2_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint('a', 'b', 'c')
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'a b c\n'

def test_errprint_no_args_s2_3(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == '\n'

def test_errprint_non_string_args_s2_4(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint(1, 2.5, None, [1, 2])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == '1 2.5 None [1, 2]\n'

def test_errprint_mixed_args_s2_5(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint('error:', 42, 'occurred')
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'error: 42 occurred\n'

def test_errprint_exit_code_s2_6(capsys):
    with pytest.raises(SystemExit) as exc_info:
        errprint('fatal')
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.endswith('\n')
    assert captured.err.count('\n') == 1

# === Segment 3 ===
import pytest
from tabnanny import Whitespace

def _make_ws(indent_levels):
    """Helper: build a Whitespace whose indent_level(ts) returns indent_levels[ts]."""
    ws = Whitespace.__new__(Whitespace)
    ws.indent_level = lambda ts, _levels=indent_levels: _levels.get(ts, 0)
    ws.longest_run_of_spaces = lambda _levels=indent_levels: max(_levels) if _levels else 0
    return ws

def test_not_equal_witness_identical_whitespace_s3_1():
    ws1 = _make_ws({1: 0, 2: 4, 3: 8})
    ws2 = _make_ws({1: 0, 2: 4, 3: 8})
    assert ws1.not_equal_witness(ws2) == []

def test_not_equal_witness_single_difference_s3_2():
    ws1 = _make_ws({1: 0, 2: 4, 3: 8})
    ws2 = _make_ws({1: 0, 2: 4, 3: 12})
    result = ws1.not_equal_witness(ws2)
    assert result == [(3, 8, 12)]

def test_not_equal_witness_multiple_differences_s3_3():
    ws1 = _make_ws({1: 0, 2: 4, 3: 8, 4: 12})
    ws2 = _make_ws({1: 0, 2: 8, 3: 8, 4: 16})
    result = ws1.not_equal_witness(ws2)
    assert result == [(2, 4, 8), (4, 12, 16)]

def test_not_equal_witness_empty_whitespace_s3_4():
    ws1 = _make_ws({})
    ws2 = _make_ws({})
    assert ws1.not_equal_witness(ws2) == []

def test_not_equal_witness_one_empty_s3_5():
    ws1 = _make_ws({})
    ws2 = _make_ws({1: 4})
    result = ws1.not_equal_witness(ws2)
    assert result == [(1, 0, 4)]

def test_not_equal_witness_uses_max_longest_run_s3_6():
    ws1 = _make_ws({1: 0, 2: 4})
    ws2 = _make_ws({1: 0, 2: 4, 3: 8})
    result = ws1.not_equal_witness(ws2)
    assert result == [(3, 0, 8)]

def test_not_equal_witness_returns_tuples_s3_7():
    ws1 = _make_ws({1: 0, 2: 4})
    ws2 = _make_ws({1: 0, 2: 8})
    result = ws1.not_equal_witness(ws2)
    assert len(result) == 1
    assert isinstance(result[0], tuple)
    assert len(result[0]) == 3

def test_not_equal_witness_symmetric_difference_s3_8():
    ws1 = _make_ws({1: 0, 2: 4, 3: 8})
    ws2 = _make_ws({1: 0, 2: 8, 3: 8})
    forward = ws1.not_equal_witness(ws2)
    backward = ws2.not_equal_witness(ws1)
    assert forward == [(2, 4, 8)]
    assert backward == [(2, 8, 4)]

def test_not_equal_witness_ordering_by_ts_s3_9():
    ws1 = _make_ws({1: 0, 2: 4, 3: 8, 4: 12})
    ws2 = _make_ws({1: 0, 2: 8, 3: 8, 4: 16})
    result = ws1.not_equal_witness(ws2)
    ts_values = [t[0] for t in result]
    assert ts_values == sorted(ts_values)

# === Segment 4 ===
import pytest
from tabnanny import Whitespace

def make_ws_s4(text):
    return Whitespace(text)

def test_not_less_witness_returns_list_of_tuples_s4_1():
    ws1 = make_ws_s4('')
    ws2 = make_ws_s4('')
    result = ws1.not_less_witness(ws2)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 3

def test_not_less_witness_identical_whitespace_s4_2():
    ws1 = make_ws_s4('')
    ws2 = make_ws_s4('')
    result = ws1.not_less_witness(ws2)
    n = max(ws1.longest_run_of_spaces(), ws2.longest_run_of_spaces()) + 1
    assert len(result) == n
    for ts, a, b in result:
        assert a == b

def test_not_less_witness_ts_values_in_range_s4_3():
    ws1 = make_ws_s4('')
    ws2 = make_ws_s4('')
    result = ws1.not_less_witness(ws2)
    n = max(ws1.longest_run_of_spaces(), ws2.longest_run_of_spaces()) + 1
    for ts, _, _ in result:
        assert 1 <= ts <= n

def test_not_less_witness_self_comparison_s4_4():
    ws = make_ws_s4('')
    result = ws.not_less_witness(ws)
    n = ws.longest_run_of_spaces() + 1
    assert len(result) == n
    for ts, a, b in result:
        assert a == b
        assert a == ws.indent_level(ts)

def test_not_less_witness_returns_only_satisfying_entries_s4_5():
    ws1 = make_ws_s4('')
    ws2 = make_ws_s4('')
    result = ws1.not_less_witness(ws2)
    n = max(ws1.longest_run_of_spaces(), ws2.longest_run_of_spaces()) + 1
    for ts in range(1, n + 1):
        if ws1.indent_level(ts) >= ws2.indent_level(ts):
            assert any((entry[0] == ts for entry in result))
        else:
            assert not any((entry[0] == ts for entry in result))

def test_not_less_witness_entries_match_indent_levels_s4_6():
    ws1 = make_ws_s4('')
    ws2 = make_ws_s4('')
    result = ws1.not_less_witness(ws2)
    for ts, a, b in result:
        assert a == ws1.indent_level(ts)
        assert b == ws2.indent_level(ts)
        assert a >= b

# === Segment 5 ===
import pytest
from tabnanny import Whitespace

def make_ws_s5(norm, nt=0):
    ws = Whitespace.__new__(Whitespace)
    ws.norm = norm
    ws.nt = nt
    return ws

def test_indent_level_basic_s5_1():
    ws = make_ws_s5(([0, 0, 0, 0], 0), nt=0)
    assert ws.indent_level(8) == 0

def test_indent_level_trailing_only_s5_2():
    ws = make_ws_s5(([0, 0, 0, 0], 4), nt=0)
    assert ws.indent_level(8) == 4

def test_indent_level_nt_only_s5_3():
    ws = make_ws_s5(([0, 0, 0, 0], 0), nt=3)
    assert ws.indent_level(8) == 24

def test_indent_level_count_below_tabsize_s5_4():
    ws = make_ws_s5(([5, 5, 5, 5, 0, 0, 0, 0], 0), nt=0)
    assert ws.indent_level(8) == 0

def test_indent_level_count_at_tabsize_s5_5():
    count = [0] * 9
    count[8] = 2
    ws = make_ws_s5((count, 0), nt=0)
    assert ws.indent_level(8) == 8 * (1 * 2)

def test_indent_level_count_above_tabsize_s5_6():
    count = [0] * 20
    count[8] = 1
    count[16] = 2
    ws = make_ws_s5((count, 0), nt=0)
    expected = 8 * (1 * 1 + 2 * 2)
    assert ws.indent_level(8) == expected

def test_indent_level_combined_s5_7():
    count = [0] * 20
    count[8] = 1
    count[16] = 2
    ws = make_ws_s5((count, 3), nt=4)
    expected = 3 + 8 * (1 * 1 + 2 * 2 + 4)
    assert ws.indent_level(8) == expected

def test_indent_level_tabsize_one_s5_8():
    count = [0, 1, 2, 3]
    ws = make_ws_s5((count, 0), nt=0)
    assert ws.indent_level(1) == 1 + 4 + 9

def test_indent_level_tabsize_larger_than_count_s5_9():
    count = [1, 2, 3]
    ws = make_ws_s5((count, 5), nt=2)
    assert ws.indent_level(10) == 5 + 10 * 2

def test_indent_level_empty_count_s5_10():
    ws = make_ws_s5(([], 7), nt=1)
    assert ws.indent_level(4) == 7 + 4 * 1

def test_indent_level_zero_tabsize_raises_s5_11():
    ws = make_ws_s5(([0, 0, 0], 0), nt=0)
    with pytest.raises(ZeroDivisionError):
        ws.indent_level(0)

# === Segment 6 ===
import pytest
from tabnanny import format_witnesses

def test_format_witnesses_single_s6_1():
    w = [(4, 0)]
    assert format_witnesses(w) == 'at tab size 4'

def test_format_witnesses_multiple_s6_2():
    w = [(4, 0), (8, 1), (2, 3)]
    assert format_witnesses(w) == 'at tab sizes 4, 8, 2'

def test_format_witnesses_two_s6_3():
    w = [(1, 0), (2, 0)]
    assert format_witnesses(w) == 'at tab sizes 1, 2'

def test_format_witnesses_empty_s6_4():
    w = []
    assert format_witnesses(w) == 'at tab size '

def test_format_witnesses_tuple_input_s6_5():
    w = ((3, 0), (5, 1))
    assert format_witnesses(w) == 'at tab sizes 3, 5'

def test_format_witnesses_negative_and_zero_s6_6():
    w = [(0, 0), (-1, 2)]
    assert format_witnesses(w) == 'at tab sizes 0, -1'

def test_format_witnesses_large_values_s6_7():
    w = [(10 ** 6, 0), (10 ** 9, 1)]
    assert format_witnesses(w) == 'at tab sizes 1000000, 1000000000'

def test_format_witnesses_returns_str_s6_8():
    result = format_witnesses([(4, 0)])
    assert isinstance(result, str)

def test_format_witnesses_uses_only_first_element_s6_9():
    w = [(4, 99), (8, -5)]
    assert format_witnesses(w) == 'at tab sizes 4, 8'

# === Segment 7 ===
import pytest
from tabnanny import Whitespace

def make_ws_s7(norm):
    ws = Whitespace('')
    ws.norm = norm
    return ws

def test_equal_same_norm_s7_1():
    a = make_ws_s7('    ')
    b = make_ws_s7('    ')
    assert a.equal(b) is True

def test_equal_different_norm_s7_2():
    a = make_ws_s7('    ')
    b = make_ws_s7('\t')
    assert a.equal(b) is False

def test_equal_empty_norm_s7_3():
    a = make_ws_s7('')
    b = make_ws_s7('')
    assert a.equal(b) is True

def test_equal_self_s7_4():
    a = make_ws_s7('  \t  ')
    assert a.equal(a) is True

def test_equal_returns_bool_s7_5():
    a = make_ws_s7('x')
    b = make_ws_s7('x')
    result = a.equal(b)
    assert isinstance(result, bool)

def test_equal_uses_norm_attribute_s7_6():
    a = make_ws_s7('abc')
    b = make_ws_s7('abc')
    assert a.equal(b) is True
    b.norm = 'abd'
    assert a.equal(b) is False

def test_equal_missing_norm_raises_s7_7():
    a = make_ws_s7('  ')
    b = Whitespace('')
    del b.norm
    with pytest.raises(AttributeError):
        a.equal(b)

# === Segment 8 ===
import pytest
import tokenize
import io
from tabnanny import _process_tokens, NannyNag, Whitespace, format_witnesses

def _tokenize(source):
    """Helper: tokenize a source string into a list of tokens."""
    return list(tokenize.generate_tokens(io.StringIO(source).readline))

def test_process_tokens_simple_valid_s8_1():
    source = 'if True:\n    x = 1\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_empty_s8_2():
    tokens = _tokenize('')
    _process_tokens(tokens)

def test_process_tokens_flat_s8_3():
    source = 'x = 1\ny = 2\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_nested_valid_s8_4():
    source = 'def f():\n    if True:\n        return 1\n    return 0\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_bad_indent_not_greater_s8_5():
    tokens = [(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), (tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), (tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n')]
    _process_tokens(tokens)

def test_process_tokens_indent_not_greater_raises_s8_6():
    tokens = [(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), (tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), (tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), (tokenize.NEWLINE, '\n', (2, 5), (2, 6), '\n'), (tokenize.INDENT, '    ', (3, 0), (3, 4), '    y = 2\n'), (tokenize.NAME, 'y', (3, 4), (3, 5), '    y = 2\n')]
    with pytest.raises(NannyNag) as exc_info:
        _process_tokens(tokens)
    assert 'indent not greater' in str(exc_info.value)

def test_process_tokens_indent_not_equal_raises_s8_7():
    tokens = [(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), (tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), (tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), (tokenize.NEWLINE, '\n', (2, 5), (2, 6), '\n'), (tokenize.NAME, 'y', (3, 2), (3, 3), '  y = 2\n')]
    with pytest.raises(NannyNag) as exc_info:
        _process_tokens(tokens)
    assert 'indent not equal' in str(exc_info.value)

def test_process_tokens_dedent_then_equal_s8_8():
    source = 'if True:\n    x = 1\ny = 2\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_comment_and_nl_ignored_s8_9():
    source = 'if True:\n    # comment\n    x = 1\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_endmarker_after_indent_s8_10():
    source = 'if True:\n    x = 1'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_multiple_dedents_s8_11():
    source = 'if True:\n    if True:\n        x = 1\ny = 2\n'
    tokens = _tokenize(source)
    _process_tokens(tokens)

def test_process_tokens_raises_nanny_nag_attributes_s8_12():
    tokens = [(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), (tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), (tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), (tokenize.NEWLINE, '\n', (2, 5), (2, 6), '\n'), (tokenize.NAME, 'y', (3, 2), (3, 3), '  y = 2\n')]
    with pytest.raises(NannyNag) as exc_info:
        _process_tokens(tokens)
    assert exc_info.value.lineno == 3

# === Segment 9 ===
import sys
from unittest import mock
import tabnanny

def test_main_reaches_try_block_s9_1():
    """
    Test that main() reaches and executes the try block at line 44.
    
    The main() function is only invoked when tabnanny is run as a script
    (via the `if __name__ == '__main__': main()` guard at the bottom of
    the module). Existing tests exercise helper functions like check()
    and process_tokens() but never call main() directly, so line 44
    (the `try:` statement) is never executed.
    
    To reach line 44 we must:
      1. Import the tabnanny module.
      2. Provide a sane sys.argv so getopt parsing inside main() does
         not blow up before/at the try block.
      3. Call tabnanny.main() directly.
      4. Tolerate SystemExit (main() may call sys.exit()).
    
    We additionally mock getopt.getopt to prove that execution actually
    continued past line 44 into the try body.
    """
    original_argv = sys.argv
    try:
        sys.argv = ['tabnanny']
        with mock.patch('getopt.getopt') as mock_getopt:
            mock_getopt.return_value = ([], [])
            try:
                tabnanny.main()
            except SystemExit:
                pass
            mock_getopt.assert_called_once()
    finally:
        sys.argv = original_argv

# === Segment 10 ===
import os
import sys
import tempfile
import tabnanny

def test_check_reaches_line_86_s10_1():
    """Test that tabnanny.check() executes line 86 (for name in names:).

    Line 86 is only reached when check() is called with a real directory
    (not a symlink).  We create a temporary directory containing a Python
    file so that the loop body also executes, and we use sys.settrace to
    record which lines of tabnanny.py are actually executed.
    """
    executed_lines = set()

    def tracer(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename.endswith('tabnanny.py'):
            executed_lines.add(frame.f_lineno)
        return tracer
    with tempfile.TemporaryDirectory() as tmpdir:
        pyfile = os.path.join(tmpdir, 'sample.py')
        with open(pyfile, 'w') as f:
            f.write('x = 1\n')
        old_tracer = sys.gettrace()
        sys.settrace(tracer)
        try:
            tabnanny.check(tmpdir)
        finally:
            sys.settrace(old_tracer)
    assert 86 in executed_lines, f'Line 86 was not executed. Executed lines in tabnanny: {sorted(executed_lines)}'

# === Segment 11 ===
import sys
import tabnanny

def test_main_reaches_global_statement_s11_1(monkeypatch, tmp_path):
    """
    Test that main() executes the global statement at line 43
    (`global verbose, filename_only`).

    Strategy:
    1. main() is only invoked when tabnanny is run as a script, so we must
       call tabnanny.main() directly.
    2. main() reads sys.argv via getopt, so we patch sys.argv to a controlled
       value that includes the '-q' flag and a valid Python file.
    3. Reset the module-level globals so we can observe the effect of the
       `global` declaration.
    4. After main() runs, the `global` statement must have taken effect,
       allowing main() to mutate tabnanny.filename_only.
    """
    test_file = tmp_path / 'valid.py'
    test_file.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', str(test_file)])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    tabnanny.main()
    assert tabnanny.filename_only == 1
    assert tabnanny.verbose == 0

def test_main_reaches_global_statement_with_verbose_s11_2(monkeypatch, tmp_path):
    """
    Companion test: exercise the same global statement via the '-v' flag,
    proving that `verbose` is also correctly bound to the module global.
    """
    test_file = tmp_path / 'valid.py'
    test_file.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', str(test_file)])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    tabnanny.main()
    assert tabnanny.verbose == 1
    assert tabnanny.filename_only == 0

# === Segment 12 ===
import sys
import pytest
import tabnanny

def test_main_verbose_flag_reaches_global_s12_1(monkeypatch, tmp_path):
    f = tmp_path / 'ok.py'
    f.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', str(f)])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    tabnanny.main()
    assert tabnanny.verbose == 1
    assert tabnanny.filename_only == 0

def test_main_no_args_reaches_global_s12_2(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.main()
    assert excinfo.value.code == 1
    assert tabnanny.verbose == 0
    assert tabnanny.filename_only == 0

def test_main_check_path_reaches_global_s12_3(monkeypatch, tmp_path):
    f = tmp_path / 'bad.py'
    f.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', str(f)])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    tabnanny.main()
    assert tabnanny.verbose == 0
    assert tabnanny.filename_only == 0

# === Segment 13 ===
import sys
import getopt
from unittest import mock
import tabnanny

def test_main_handles_getopt_error_s13_1():
    """
    Execute line 47: `errprint(msg)` inside the `except getopt.error` block.

    The closest existing test mocks getopt.getopt to *return* ([], []),
    so the try block succeeds and the except clause is never entered.
    To reach line 47 we must make getopt.getopt *raise* getopt.error.

    Note: after the except block, main() continues to `for o, a in opts:`,
    which raises UnboundLocalError because `opts` was never assigned.
    We therefore expect that error to propagate after errprint is called.
    """
    original_argv = sys.argv
    try:
        sys.argv = ['tabnanny']
        with mock.patch('getopt.getopt', side_effect=getopt.error('bad option')) as mock_getopt, mock.patch('tabnanny.errprint') as mock_errprint:
            try:
                tabnanny.main()
            except UnboundLocalError:
                pass
            mock_getopt.assert_called_once()
            mock_errprint.assert_called_once()
            args, kwargs = mock_errprint.call_args
            assert len(args) == 1
            assert isinstance(args[0], getopt.error)
            assert str(args[0]) == 'bad option'
    finally:
        sys.argv = original_argv

# === Segment 14 ===
import os
import tempfile
import tabnanny

def test_check_verbose_listing_directory_s14_1(capsys):
    """Test that tabnanny.check() executes line 84.

    Line 84 is inside the `if verbose:` block.  We set tabnanny.verbose
    to a truthy value and call check() on a real directory so that the
    print statement is executed.
    """
    original_verbose = tabnanny.verbose
    tabnanny.verbose = 1
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tabnanny.check(tmpdir)
    finally:
        tabnanny.verbose = original_verbose
    captured = capsys.readouterr()
    assert 'listing directory' in captured.out, f"Expected 'listing directory' in output, got: {captured.out!r}"

# === Segment 15 ===
import os
import sys
import tempfile
import tabnanny

def test_check_reaches_line_101_s15_1():
    """Test that tabnanny.check() executes line 101.

    Line 101 is:
        print("checking %r ..." % file)

    It is guarded by `if verbose > 1:` at line 100, and is only reached
    when check() is called on a non-directory (or a symlink to a
    directory) so that the directory branch at line 82 is skipped.

    We create a temporary Python file, set tabnanny.verbose to 2, and
    call tabnanny.check() on the file.  sys.settrace records which lines
    of tabnanny.py are actually executed so we can assert line 101 ran.
    """
    executed_lines = set()

    def tracer(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename.endswith('tabnanny.py'):
            executed_lines.add(frame.f_lineno)
        return tracer
    with tempfile.TemporaryDirectory() as tmpdir:
        pyfile = os.path.join(tmpdir, 'sample.py')
        with open(pyfile, 'w') as f:
            f.write('x = 1\n')
        old_verbose = tabnanny.verbose
        old_tracer = sys.gettrace()
        tabnanny.verbose = 2
        sys.settrace(tracer)
        try:
            tabnanny.check(pyfile)
        finally:
            sys.settrace(old_tracer)
            tabnanny.verbose = old_verbose
    assert 101 in executed_lines, f'Line 101 was not executed. Executed lines in tabnanny: {sorted(executed_lines)}'

# === Segment 16 ===
import sys
import tabnanny

def test_check_reaches_indentation_error_return_s16_1(monkeypatch, tmp_path):
    f = tmp_path / 'bad_indent.py'
    f.write_text('if True:\n    x = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', str(f)])
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    tabnanny.main()
    assert tabnanny.verbose == 0
    assert tabnanny.filename_only == 0

# === Segment 17 ===
import sys
import pytest
import tabnanny

def test_check_syntax_error_returns_s17_1(monkeypatch, tmp_path):
    f = tmp_path / 'syntaxerr.py'
    f.write_text('x = 1\n')

    def raise_syntax_error(tokens):
        raise SyntaxError('boom')
    monkeypatch.setattr(tabnanny, 'process_tokens', raise_syntax_error)
    with pytest.raises(SystemExit):
        tabnanny.check(str(f))

# === Segment 18 ===
import sys
import pytest
import tabnanny

def test_check_syntax_error_reaches_return_s18_1(monkeypatch, tmp_path):
    f = tmp_path / 'syntaxerr.py'
    f.write_text('x = 1\n')

    def raise_syntax_error(tokens):
        raise SyntaxError('boom')
    monkeypatch.setattr(tabnanny, 'errprint', lambda *args: None)
    monkeypatch.setattr(tabnanny, 'process_tokens', raise_syntax_error)
    tabnanny.check(str(f))

# === Segment 19 ===
import sys
import tabnanny

def test_check_verbose_prints_tab_trouble_s19_1(monkeypatch, tmp_path, capsys):
    f = tmp_path / 'bad.py'
    f.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(f))
    captured = capsys.readouterr()
    assert 'trouble in tab city' in captured.out
