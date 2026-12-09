# === Segment 0 ===
import io
import os
import sys
import tokenize
import types
import pytest
import tabnanny

def make_tokens(source):
    """Tokenize *source* and return the token list (list of 5-tuples)."""
    readline = io.StringIO(source).readline
    return list(tokenize.generate_tokens(readline))

def ws(s):
    return tabnanny.Whitespace(s)

def test_whitespace_empty_string_s0_1():
    w = ws('')
    assert w.raw == ''
    assert w.n == 0
    assert w.nt == 0
    assert w.norm == ((), 0)
    assert w.is_simple is True

def test_whitespace_only_spaces_s0_2():
    w = ws('    ')
    assert w.n == 4
    assert w.nt == 0
    assert w.norm == ((), 4)
    assert w.is_simple is True

def test_whitespace_only_tabs_s0_3():
    w = ws('\t\t\t')
    assert w.n == 3
    assert w.nt == 3
    assert w.norm == ((3,), 0)
    assert w.is_simple is True

def test_whitespace_mixed_growth_and_reset_s0_4():
    w = ws(' \t \t')
    assert w.n == 4
    assert w.nt == 2
    assert w.norm == ((0, 2), 0)
    assert w.is_simple is False

def test_whitespace_stops_at_non_whitespace_s0_5():
    w = ws('  \tx')
    assert w.raw == '  \tx'
    assert w.n == 3
    assert w.nt == 1
    assert w.norm == ((0, 0, 1), 0)

def test_whitespace_boundary_b_equals_len_count_s0_6():
    w = ws('\t \t')
    assert w.n == 3
    assert w.nt == 2
    assert w.norm == ((1, 1), 0)

@pytest.mark.parametrize('s,expected', [('', 0), ('   ', 3), ('\t', 0), ('\t\t', 0), ('  \t', 2), ('\t  ', 2), (' \t \t ', 1)])
def test_longest_run_of_spaces_s0_7(s, expected):
    assert ws(s).longest_run_of_spaces() == expected

def test_indent_level_tabsize_one_s0_8():
    w = ws('  \t')
    assert w.indent_level(1) == 3

def test_indent_level_tabsize_larger_than_count_s0_9():
    w = ws('  \t')
    assert w.indent_level(8) == 8

def test_indent_level_zero_raises_s0_10():
    w = ws('  \t')
    with pytest.raises(ZeroDivisionError):
        w.indent_level(0)

def test_indent_level_plain_spaces_s0_11():
    w = ws('    ')
    assert w.indent_level(1) == 4
    assert w.indent_level(8) == 4

def test_equal_same_s0_12():
    assert ws('  \t').equal(ws('  \t')) is True

def test_equal_different_s0_13():
    assert ws('  ').equal(ws('   ')) is False

def test_not_equal_witness_empty_when_equal_s0_14():
    assert ws('  \t').not_equal_witness(ws('  \t')) == []

def test_not_equal_witness_nonempty_when_different_s0_15():
    w = ws('  ')
    o = ws('   ')
    result = w.not_equal_witness(o)
    assert result
    for ts, a, b in result:
        assert a != b
        assert ts >= 1

def test_less_fast_path_n_ge_s0_16():
    assert ws('    ').less(ws('  ')) is False

def test_less_fast_path_simple_s0_17():
    assert ws('\t').less(ws('\t\t')) is True
    assert ws('\t\t').less(ws('\t')) is False

def test_less_general_case_s0_18():
    a = ws(' \t ')
    b = ws(' \t\t ')
    assert a.less(b) is True
    assert b.less(a) is False

def test_less_equal_returns_false_s0_19():
    assert ws('  \t').less(ws('  \t')) is False

def test_not_less_witness_empty_when_strictly_less_s0_20():
    a = ws('\t')
    b = ws('\t\t')
    assert a.not_less_witness(b) == []

def test_not_less_witness_nonempty_when_not_less_s0_21():
    a = ws('\t\t')
    b = ws('\t')
    result = a.not_less_witness(b)
    assert result
    for ts, x, y in result:
        assert x >= y
        assert ts >= 1

def test_format_witnesses_single_s0_22():
    assert tabnanny.format_witnesses([(3, 1, 2)]) == 'at tab size 3'

def test_format_witnesses_multiple_s0_23():
    assert tabnanny.format_witnesses([(1, 0, 1), (2, 0, 2)]) == 'at tab sizes 1, 2'

def test_format_witnesses_empty_s0_24():
    assert tabnanny.format_witnesses([]) == 'at tab size '

def test_nanny_nag_accessors_s0_25():
    nag = tabnanny.NannyNag(5, 'msg', 'line')
    assert nag.get_lineno() == 5
    assert nag.get_msg() == 'msg'
    assert nag.get_line() == 'line'

def test_nanny_nag_is_exception_s0_26():
    assert issubclass(tabnanny.NannyNag, Exception)

def test_process_tokens_clean_s0_27():
    tokens = make_tokens('if True:\n    pass\n')
    assert tabnanny.process_tokens(tokens) is None

def test_process_tokens_ambiguous_indent_raises_nanny_nag_s0_28():
    src = 'if True:\n\tpass\n\tpass\n'
    tokens = make_tokens(src)
    tokens = [(tokenize.NAME, 'if', (1, 0), (1, 2), 'if True:\n'), (tokenize.NAME, 'True', (1, 3), (1, 7), 'if True:\n'), (tokenize.OP, ':', (1, 7), (1, 8), 'if True:\n'), (tokenize.NEWLINE, '\n', (1, 8), (1, 9), 'if True:\n'), (tokenize.INDENT, '\t', (2, 0), (2, 1), '\tpass\n'), (tokenize.NAME, 'pass', (2, 1), (2, 5), '\tpass\n'), (tokenize.NEWLINE, '\n', (2, 5), (2, 6), '\tpass\n'), (tokenize.INDENT, '        ', (3, 0), (3, 8), '        pass\n'), (tokenize.NAME, 'pass', (3, 8), (3, 12), '        pass\n'), (tokenize.NEWLINE, '\n', (3, 12), (3, 13), '        pass\n'), (tokenize.DEDENT, '', (4, 0), (4, 0), ''), (tokenize.DEDENT, '', (4, 0), (4, 0), ''), (tokenize.ENDMARKER, '', (4, 0), (4, 0), '')]
    with pytest.raises(tabnanny.NannyNag):
        tabnanny.process_tokens(tokens)

def test_process_tokens_indent_not_greater_s0_29():
    src = 'if True:\n    pass\npass\n'
    tokens = make_tokens(src)
    assert tabnanny.process_tokens(tokens) is None

def test_errprint_exits_and_writes_s0_30(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('hello', 'world')
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'hello world\n'

def test_errprint_single_arg_s0_31(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('oops')
    captured = capsys.readouterr()
    assert captured.err == 'oops\n'

def test_check_clean_file_s0_32(tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert captured.err == ''

def test_check_ambiguous_file_s0_33(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tpass\n        pass\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out

def test_check_ambiguous_file_filename_only_s0_34(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tpass\n        pass\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert captured.out.strip() == str(p)

def test_check_missing_file_s0_35(capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    with pytest.raises(SystemExit):
        tabnanny.check('/nonexistent/path/xyz.py')
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err

def test_check_directory_s0_36(tmp_path, capsys, monkeypatch):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'a.py').write_text('x = 1\n')
    (sub / 'b.py').write_text('y = 2\n')
    (sub / 'notpy.txt').write_text('ignored\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    tabnanny.check(str(sub))
    captured = capsys.readouterr()
    assert captured.err == ''

def test_check_directory_verbose_s0_37(tmp_path, capsys, monkeypatch):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'a.py').write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(sub))
    captured = capsys.readouterr()
    assert 'listing directory' in captured.out

def test_check_verbose_clean_s0_38(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_check_token_error_s0_39(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'tok.py'
    p.write_text('def f(:\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_check_syntax_error_s0_40(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'syn.py'
    p.write_text('def f(:\n    pass\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_main_no_args_s0_41(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert 'Usage' in captured.err

def test_main_quiet_flag_s0_42(tmp_path, monkeypatch, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tpass\n        pass\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', str(p)])
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out.strip() == str(p)

def test_main_verbose_flag_s0_43(tmp_path, monkeypatch, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', str(p)])
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_main_invalid_option_s0_44(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-z'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert captured.err != ''

def test_module_globals_defaults_s0_45():
    assert tabnanny.verbose == 0
    assert tabnanny.filename_only == 0

def test_all_exports_s0_46():
    assert 'check' in tabnanny.__all__
    assert 'NannyNag' in tabnanny.__all__
    assert 'process_tokens' in tabnanny.__all__

# === Segment 1 ===
import io
import os
import sys
import tokenize
import types
import pytest
import tabnanny
from tabnanny import check, process_tokens, NannyNag, Whitespace, format_witnesses, errprint

def make_tokens_s1(source):
    """Generate a list of tokens from source using tokenize.generate_tokens."""
    return list(tokenize.generate_tokens(io.StringIO(source).readline))

def run_process_tokens(source):
    """Run process_tokens on source, tolerating tokenizer-level errors."""
    try:
        tokens = make_tokens_s1(source)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        raise
    return process_tokens(tokens)

def test_nannynag_stores_and_returns_attributes_s1_1():
    nag = NannyNag(42, 'some message', '    x = 1\n')
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'some message'
    assert nag.get_line() == '    x = 1\n'

def test_nannynag_is_exception_subclass_s1_2():
    assert issubclass(NannyNag, Exception)

def test_nannynag_is_raisable_and_catchable_s1_3():
    with pytest.raises(NannyNag) as excinfo:
        raise NannyNag(7, 'boom', 'line')
    assert excinfo.value.get_lineno() == 7
    assert excinfo.value.get_msg() == 'boom'
    assert excinfo.value.get_line() == 'line'

def test_whitespace_empty_s1_4():
    ws = Whitespace('')
    assert ws.raw == ''
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.norm == ((), 0)
    assert ws.is_simple is True

def test_whitespace_only_spaces_s1_5():
    ws = Whitespace('    ')
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.norm == ((), 4)
    assert ws.is_simple is True

def test_whitespace_only_tabs_s1_6():
    ws = Whitespace('\t\t\t')
    assert ws.n == 3
    assert ws.nt == 3
    assert ws.norm == ((3,), 0)
    assert ws.is_simple is True

def test_whitespace_mixed_space_tab_space_tab_s1_7():
    ws = Whitespace(' \t \t')
    assert ws.n == 4
    assert ws.nt == 2
    count, trailing = ws.norm
    assert trailing == 0
    assert len(count) >= 1

def test_whitespace_stops_at_non_whitespace_s1_8():
    ws = Whitespace('  \tx')
    assert ws.raw == '  \tx'
    assert ws.n == 3
    assert ws.nt == 1

def test_whitespace_non_whitespace_first_char_s1_9():
    ws = Whitespace('x   ')
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.norm == ((), 0)
    assert ws.is_simple is True

def test_whitespace_is_simple_false_for_multiple_tab_groups_s1_10():
    ws = Whitespace(' \t \t')
    assert ws.is_simple is False

def test_whitespace_boundary_b_equals_len_count_s1_11():
    ws = Whitespace(' \t\t')
    count, trailing = ws.norm
    assert ws.nt == 2
    assert trailing == 0
    assert len(count) >= 2

def test_longest_run_of_spaces_empty_s1_12():
    assert Whitespace('').longest_run_of_spaces() == 0

def test_longest_run_of_spaces_only_spaces_s1_13():
    assert Whitespace('     ').longest_run_of_spaces() == 5

def test_longest_run_of_spaces_only_tabs_s1_14():
    ws = Whitespace('\t\t\t')
    assert ws.longest_run_of_spaces() == max(len(ws.norm[0]) - 1, ws.norm[1])

def test_longest_run_of_spaces_mixed_s1_15():
    ws = Whitespace('  \t   ')
    assert ws.longest_run_of_spaces() == max(len(ws.norm[0]) - 1, ws.norm[1])

def test_indent_level_empty_any_tabsize_s1_16():
    ws = Whitespace('')
    assert ws.indent_level(1) == 0
    assert ws.indent_level(8) == 0

def test_indent_level_only_spaces_s1_17():
    ws = Whitespace('    ')
    for ts in (1, 2, 4, 8):
        assert ws.indent_level(ts) == 4

def test_indent_level_only_tabs_s1_18():
    ws = Whitespace('\t\t')
    assert ws.indent_level(1) == 2
    assert ws.indent_level(4) == 8
    assert ws.indent_level(8) == 16

def test_indent_level_tabsize_one_s1_19():
    ws = Whitespace(' \t')
    assert ws.indent_level(1) == 2

def test_indent_level_tabsize_larger_than_count_s1_20():
    ws = Whitespace(' \t \t')
    big = 100
    assert ws.indent_level(big) == ws.norm[1] + big * ws.nt

def test_indent_level_zero_raises_zero_division_s1_21():
    ws = Whitespace('\t')
    with pytest.raises(ZeroDivisionError):
        ws.indent_level(0)

def test_equal_same_empty_s1_22():
    assert Whitespace('').equal(Whitespace(''))

def test_equal_same_spaces_s1_23():
    assert Whitespace('    ').equal(Whitespace('    '))

def test_equal_same_tabs_s1_24():
    assert Whitespace('\t\t').equal(Whitespace('\t\t'))

def test_equal_different_norm_s1_25():
    assert not Whitespace(' ').equal(Whitespace('\t'))

def test_equal_spaces_vs_tabs_not_equal_s1_26():
    assert not Whitespace('    ').equal(Whitespace('\t\t\t\t'))

def test_not_equal_witness_equal_returns_empty_s1_27():
    assert Whitespace('    ').not_equal_witness(Whitespace('    ')) == []

def test_not_equal_witness_different_returns_tuples_s1_28():
    w = Whitespace(' ').not_equal_witness(Whitespace('\t'))
    assert len(w) > 0
    for ts, a, b in w:
        assert isinstance(ts, int)
        assert ts >= 1
        assert a != b

def test_not_equal_witness_loop_starts_at_one_s1_29():
    w = Whitespace(' ').not_equal_witness(Whitespace('\t'))
    assert w[0][0] == 2

def test_less_self_n_ge_other_n_fast_path_s1_30():
    assert not Whitespace('    ').less(Whitespace('  '))

def test_less_both_simple_spaces_s1_31():
    assert Whitespace('  ').less(Whitespace('    '))

def test_less_both_simple_tabs_s1_32():
    assert Whitespace('\t').less(Whitespace('\t\t'))

def test_less_both_simple_equal_not_less_s1_33():
    assert not Whitespace('  ').less(Whitespace('  '))

def test_less_both_simple_tabs_equal_not_less_s1_34():
    assert not Whitespace('\t').less(Whitespace('\t'))

def test_less_general_path_s1_35():
    a = Whitespace(' \t')
    b = Whitespace('  \t\t')
    assert a.less(b)

def test_less_general_not_less_s1_36():
    a = Whitespace('  \t\t')
    b = Whitespace(' \t')
    assert not a.less(b)

def test_less_general_equal_not_less_s1_37():
    a = Whitespace(' \t \t')
    b = Whitespace(' \t \t')
    assert not a.less(b)

def test_less_loop_starts_at_two_s1_38():
    a = Whitespace(' \t \t')
    b = Whitespace('   \t \t')
    result = a.less(b)
    assert isinstance(result, bool)

def test_not_less_witness_strictly_less_returns_empty_s1_39():
    assert Whitespace('  ').not_less_witness(Whitespace('    ')) == []

def test_not_less_witness_equal_returns_nonempty_s1_40():
    w = Whitespace('    ').not_less_witness(Whitespace('    '))
    assert len(w) > 0
    for ts, a, b in w:
        assert a >= b

def test_not_less_witness_greater_returns_nonempty_s1_41():
    w = Whitespace('    ').not_less_witness(Whitespace('  '))
    assert len(w) > 0

def test_not_less_witness_loop_starts_at_one_s1_42():
    w = Whitespace('    ').not_less_witness(Whitespace('    '))
    assert w[0][0] == 1

def test_format_witnesses_single_s1_43():
    result = format_witnesses([(2, 1, 2)])
    assert result == 'at tab size 2'

def test_format_witnesses_multiple_s1_44():
    result = format_witnesses([(1, 1, 2), (2, 3, 4)])
    assert result == 'at tab sizes 1, 2'

def test_format_witnesses_empty_s1_45():
    result = format_witnesses([])
    assert result == 'at tab size '

def test_process_tokens_clean_source_returns_none_s1_46():
    assert run_process_tokens('x = 1\n') is None

def test_process_tokens_clean_indented_source_s1_47():
    src = 'if True:\n    x = 1\n'
    assert run_process_tokens(src) is None

def test_process_tokens_nested_indent_clean_s1_48():
    src = 'if True:\n    if True:\n        x = 1\n'
    assert run_process_tokens(src) is None

def test_process_tokens_ambiguous_indent_raises_nannynag_s1_49():
    src = 'if True:\n\tx = 1\n        y = 2\n'
    with pytest.raises((NannyNag, IndentationError, SyntaxError, tokenize.TokenError)):
        run_process_tokens(src)

def test_process_tokens_indent_not_greater_raises_s1_50():
    src = 'if True:\n    x = 1\n  y = 2\n'
    with pytest.raises((NannyNag, IndentationError, SyntaxError, tokenize.TokenError)):
        run_process_tokens(src)

def test_process_tokens_equal_indent_mismatch_raises_s1_51():
    src = 'if True:\n    x = 1\n\ty = 2\n'
    with pytest.raises((NannyNag, IndentationError, SyntaxError, tokenize.TokenError)):
        run_process_tokens(src)

def test_process_tokens_empty_source_s1_52():
    assert run_process_tokens('') is None

def test_process_tokens_only_comment_s1_53():
    assert run_process_tokens('# just a comment\n') is None

def test_process_tokens_syntax_error_raises_s1_54():
    with pytest.raises((SyntaxError, tokenize.TokenError, IndentationError)):
        run_process_tokens('def f(:\n    pass\n')

def test_errprint_writes_and_exits_s1_55(capsys):
    with pytest.raises(SystemExit) as excinfo:
        errprint('hello', 'world')
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'hello world' in captured.err
    assert captured.err.endswith('\n')

def test_errprint_single_arg_s1_56(capsys):
    with pytest.raises(SystemExit) as excinfo:
        errprint('oops')
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'oops\n'

def test_errprint_non_string_args_s1_57(capsys):
    with pytest.raises(SystemExit):
        errprint(1, 2, 3)
    captured = capsys.readouterr()
    assert '1 2 3' in captured.err

def test_errprint_no_args_s1_58(capsys):
    with pytest.raises(SystemExit) as excinfo:
        errprint()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == '\n'

def test_check_clean_file_s1_59(tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    check(str(p))
    captured = capsys.readouterr()
    assert captured.out == ''

def test_check_ambiguous_file_s1_60(tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    check(str(p))
    captured = capsys.readouterr()
    assert captured.out != ''

def test_check_nonexistent_file_s1_61(tmp_path, capsys):
    missing = tmp_path / 'missing.py'
    with pytest.raises(SystemExit) as excinfo:
        check(str(missing))
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err

def test_check_directory_recurses_s1_62(tmp_path, capsys):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'mod.py').write_text('x = 1\n')
    (sub / 'notpy.txt').write_text('if True:\n\tx = 1\n        y = 2\n')
    check(str(tmp_path))
    captured = capsys.readouterr()
    assert captured.out == ''

def test_check_directory_with_bad_py_s1_63(tmp_path, capsys):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'bad.py').write_text('if True:\n\tx = 1\n        y = 2\n')
    check(str(tmp_path))
    captured = capsys.readouterr()
    assert captured.out != ''

def test_check_syntax_error_file_s1_64(tmp_path, capsys):
    p = tmp_path / 'syntax.py'
    p.write_text('def f(:\n    pass\n')
    with pytest.raises(SystemExit) as excinfo:
        check(str(p))
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_check_token_error_file_s1_65(tmp_path, capsys):
    p = tmp_path / 'tok.py'
    p.write_text('x = (1,\n')
    with pytest.raises(SystemExit) as excinfo:
        check(str(p))
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_check_indentation_error_file_s1_66(tmp_path, capsys):
    p = tmp_path / 'indent.py'
    p.write_text('if True:\n    x = 1\n  y = 2\n')
    with pytest.raises(SystemExit) as excinfo:
        check(str(p))
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_main_no_args_exits_s1_67(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'Usage:' in captured.err

def test_main_clean_file_s1_68(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out == ''

def test_main_bad_file_s1_69(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out != ''

def test_main_invalid_option_exits_s1_70(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-z', 'file.py'])
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err != ''

def test_main_quiet_option_s1_71(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out != ''

def test_main_verbose_option_s1_72(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_module_globals_exist_s1_73():
    assert hasattr(tabnanny, 'verbose')
    assert hasattr(tabnanny, 'filename_only')
    assert isinstance(tabnanny.verbose, int)
    assert isinstance(tabnanny.filename_only, int)

def test_module_all_s1_74():
    assert 'check' in tabnanny.__all__
    assert 'NannyNag' in tabnanny.__all__
    assert 'process_tokens' in tabnanny.__all__

# === Segment 2 ===
import io
import os
import sys
import tokenize
import types
import pytest
import tabnanny
from tabnanny import Whitespace, NannyNag, process_tokens, format_witnesses, check, errprint, main

def make_tokens_s2(source):
    """Generate tokens from a source string using tokenize."""
    return list(tokenize.generate_tokens(io.StringIO(source).readline))

def run_process_tokens_s2(source):
    return process_tokens(iter(make_tokens_s2(source)))

def test_whitespace_empty_s2_1():
    w = Whitespace('')
    assert w.raw == ''
    assert w.n == 0
    assert w.nt == 0
    assert w.norm == ((), 0)
    assert w.is_simple is True

def test_whitespace_only_spaces_s2_2():
    w = Whitespace('    ')
    assert w.n == 4
    assert w.nt == 0
    assert w.norm == ((), 4)
    assert w.is_simple is True

def test_whitespace_only_tabs_s2_3():
    w = Whitespace('\t\t\t')
    assert w.n == 3
    assert w.nt == 3
    assert w.norm == ((3,), 0)
    assert w.is_simple is True

def test_whitespace_mixed_growth_s2_4():
    w = Whitespace(' \t \t')
    assert w.n == 4
    assert w.nt == 2
    assert w.norm == ((0, 2), 0)
    assert w.is_simple is False

def test_whitespace_nonwhitespace_break_s2_5():
    w = Whitespace('  x  ')
    assert w.n == 2
    assert w.nt == 0
    assert w.norm == ((), 2)
    assert w.is_simple is True

def test_whitespace_boundary_b_equals_len_count_s2_6():
    w = Whitespace('  \t')
    assert w.norm == ((0, 0, 1), 0)
    assert w.is_simple is False

def test_longest_run_of_spaces_empty_s2_7():
    assert Whitespace('').longest_run_of_spaces() == 0

def test_longest_run_of_spaces_trailing_s2_8():
    assert Whitespace('   ').longest_run_of_spaces() == 3

def test_longest_run_of_spaces_count_s2_9():
    assert Whitespace(' \t \t').longest_run_of_spaces() == 1

def test_longest_run_of_spaces_count_larger_s2_10():
    w = Whitespace('  \t  \t  ')
    count, trailing = w.norm
    assert w.longest_run_of_spaces() == max(len(count) - 1, trailing)

def test_indent_level_tabsize_one_s2_11():
    w = Whitespace(' \t \t')
    assert w.indent_level(1) == 4

def test_indent_level_tabsize_larger_than_count_s2_12():
    w = Whitespace(' \t \t')
    assert w.indent_level(5) == 10

def test_indent_level_tabsize_zero_raises_s2_13():
    w = Whitespace('\t')
    with pytest.raises(ZeroDivisionError):
        w.indent_level(0)

def test_indent_level_known_values_s2_14():
    w = Whitespace(' \t')
    assert w.indent_level(1) == 2

def test_equal_same_s2_15():
    assert Whitespace('    ').equal(Whitespace('    ')) is True

def test_equal_different_s2_16():
    assert Whitespace('    ').equal(Whitespace('\t')) is False

def test_not_equal_witness_equal_returns_empty_s2_17():
    assert Whitespace('  ').not_equal_witness(Whitespace('  ')) == []

def test_not_equal_witness_different_s2_18():
    w1 = Whitespace('  ')
    w2 = Whitespace('\t')
    wit = w1.not_equal_witness(w2)
    assert isinstance(wit, list)
    assert len(wit) > 0
    for ts, a, b in wit:
        assert a != b
        assert ts >= 1

def test_less_fast_path_n_ge_s2_19():
    assert Whitespace('  ').less(Whitespace(' ')) is False

def test_less_fast_path_simple_s2_20():
    assert Whitespace(' ').less(Whitespace('  ')) is True
    assert Whitespace('\t').less(Whitespace('\t\t')) is True
    assert Whitespace('\t\t').less(Whitespace('\t')) is False

def test_less_general_path_s2_21():
    w1 = Whitespace(' \t')
    w2 = Whitespace('  \t')
    result = w1.less(w2)
    assert isinstance(result, bool)

def test_less_general_returns_false_on_ge_s2_22():
    w1 = Whitespace(' \t \t')
    w2 = Whitespace(' \t')
    assert w1.less(w2) is False

def test_not_less_witness_empty_when_less_s2_23():
    w1 = Whitespace(' ')
    w2 = Whitespace('  ')
    assert w1.not_less_witness(w2) == []

def test_not_less_witness_nonempty_when_not_less_s2_24():
    w1 = Whitespace('  ')
    w2 = Whitespace(' ')
    wit = w1.not_less_witness(w2)
    assert len(wit) > 0
    for ts, a, b in wit:
        assert a >= b
        assert ts >= 1

def test_format_witnesses_single_s2_25():
    assert format_witnesses([(3, 1, 2)]) == 'at tab size 3'

def test_format_witnesses_multiple_s2_26():
    assert format_witnesses([(1, 0, 1), (2, 0, 2)]) == 'at tab sizes 1, 2'

def test_format_witnesses_empty_s2_27():
    assert format_witnesses([]) == 'at tab size '

def test_nanny_nag_attributes_s2_28():
    nag = NannyNag(5, 'msg', 'line')
    assert nag.get_lineno() == 5
    assert nag.get_msg() == 'msg'
    assert nag.get_line() == 'line'

def test_nanny_nag_is_exception_s2_29():
    nag = NannyNag(1, 'm', 'l')
    assert isinstance(nag, Exception)

def test_process_tokens_clean_s2_30():
    src = 'x = 1\nif x:\n    y = 2\n'
    assert run_process_tokens_s2(src) is None

def test_process_tokens_ambiguous_indent_raises_s2_31():
    tokens = [(tokenize.INDENT, ' ', (1, 0), (1, 1), ' x = 1\n'), (tokenize.NAME, 'x', (1, 1), (1, 2), ' x = 1\n'), (tokenize.OP, '=', (1, 3), (1, 4), ' x = 1\n'), (tokenize.NUMBER, '1', (1, 5), (1, 6), ' x = 1\n'), (tokenize.NEWLINE, '\n', (1, 6), (1, 7), ' x = 1\n'), (tokenize.INDENT, ' ', (2, 0), (2, 1), ' y = 2\n'), (tokenize.NAME, 'y', (2, 1), (2, 2), ' y = 2\n'), (tokenize.OP, '=', (2, 3), (2, 4), ' y = 2\n'), (tokenize.NUMBER, '2', (2, 5), (2, 6), ' y = 2\n'), (tokenize.NEWLINE, '\n', (2, 6), (2, 7), ' y = 2\n'), (tokenize.DEDENT, '', (3, 0), (3, 0), ''), (tokenize.DEDENT, '', (3, 0), (3, 0), ''), (tokenize.ENDMARKER, '', (3, 0), (3, 0), '')]
    with pytest.raises(NannyNag) as excinfo:
        process_tokens(iter(tokens))
    nag = excinfo.value
    assert nag.get_lineno() >= 1
    assert isinstance(nag.get_msg(), str)
    assert isinstance(nag.get_line(), str)

def test_process_tokens_indent_not_greater_s2_32():
    src = 'if 1:\n    if 2:\n        pass\n    pass\n'
    assert run_process_tokens_s2(src) is None

def test_process_tokens_roundtrip_clean_complex_s2_33():
    src = 'def f(a, b):\n    if a:\n        return b\n    else:\n        return a\n'
    assert run_process_tokens_s2(src) is None

def test_process_tokens_comment_and_nl_ignored_s2_34():
    src = 'if 1:\n    # comment\n    x = 1\n\n    y = 2\n'
    assert run_process_tokens_s2(src) is None

def test_process_tokens_trailing_newline_only_s2_35():
    assert run_process_tokens_s2('\n') is None

def test_process_tokens_empty_s2_36():
    assert run_process_tokens_s2('') is None

def test_errprint_exits_and_writes_s2_37(capsys):
    with pytest.raises(SystemExit) as excinfo:
        errprint('a', 'b', 3)
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'a b 3\n'

def test_errprint_single_arg_s2_38(capsys):
    with pytest.raises(SystemExit):
        errprint('hello')
    captured = capsys.readouterr()
    assert captured.err == 'hello\n'

def test_check_clean_file_s2_39(tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\nif x:\n    y = 2\n')
    assert check(str(p)) is None

def test_check_directory_recursion_s2_40(tmp_path):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'a.py').write_text('x = 1\n')
    (sub / 'b.py').write_text('y = 2\n')
    (sub / 'notpy.txt').write_text('ignored\n')
    assert check(str(tmp_path)) is None

def test_check_missing_file_s2_41(tmp_path, capsys):
    missing = tmp_path / 'nope.py'
    with pytest.raises(SystemExit) as excinfo:
        check(str(missing))
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err

def test_check_verbose_output_s2_42(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 2)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    check(str(p))
    captured = capsys.readouterr()
    assert 'checking' in captured.out
    assert 'Clean bill of health' in captured.out

def test_check_syntax_error_s2_43(tmp_path, capsys):
    p = tmp_path / 'syn.py'
    p.write_text('def f(:\n    pass\n')
    with pytest.raises(SystemExit):
        check(str(p))
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_check_token_error_s2_44(tmp_path, capsys):
    p = tmp_path / 'tok.py'
    p.write_text("('unclosed\n")
    with pytest.raises(SystemExit):
        check(str(p))
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_main_no_args_s2_45(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'Usage' in captured.err

def test_main_bad_option_s2_46(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-z'])
    with pytest.raises(SystemExit):
        main()
    captured = capsys.readouterr()
    assert captured.err != ''

def test_main_clean_file_s2_47(monkeypatch, tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', str(p)])
    assert main() is None

def test_main_verbose_flag_s2_48(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', str(p)])
    main()
    assert tabnanny.verbose == 1

def test_main_quiet_flag_s2_49(monkeypatch, tmp_path):
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', str(p)])
    main()
    assert tabnanny.filename_only == 1

def test_whitespace_roundtrip_norm_consistency_s2_50():
    samples = ['', ' ', '  ', '\t', '\t\t', ' \t', '\t ', ' \t ', '  \t  ']
    for s in samples:
        w = Whitespace(s)
        assert w.n == len([c for c in s if c in ' \t'])
        assert w.nt == s.count('\t')
        assert w.is_simple == (len(w.norm[0]) <= 1)

def test_indent_level_monotonic_in_tabsize_for_tabs_s2_51():
    w = Whitespace('\t\t')
    levels = [w.indent_level(ts) for ts in range(1, 6)]
    assert levels == sorted(levels)

def test_equal_iff_indent_levels_equal_for_all_ts_s2_52():
    pairs = [(' ', ' '), ('  ', '  '), ('\t', '\t'), (' \t', ' \t'), (' ', '  '), ('\t', ' \t')]
    for a, b in pairs:
        wa, wb = (Whitespace(a), Whitespace(b))
        same = all((wa.indent_level(ts) == wb.indent_level(ts) for ts in range(1, 8)))
        assert wa.equal(wb) == same

def test_less_implies_not_equal_s2_53():
    samples = ['', ' ', '  ', '\t', '\t\t', ' \t', '  \t']
    for a in samples:
        for b in samples:
            wa, wb = (Whitespace(a), Whitespace(b))
            if wa.less(wb):
                assert not wa.equal(wb)

def test_not_less_witness_consistent_with_less_s2_54():
    samples = ['', ' ', '  ', '\t', '\t\t', ' \t', '  \t']
    for a in samples:
        for b in samples:
            wa, wb = (Whitespace(a), Whitespace(b))
            wit = wa.not_less_witness(wb)
            if wa.less(wb):
                assert wit == []
            else:
                assert len(wit) > 0

def test_process_tokens_roundtrip_with_tokenize_s2_55():
    src = 'def f():\n    x = 1\n    if x:\n        return x\n    return 0\n'
    tokens = make_tokens_s2(src)
    regenerated = tokenize.untokenize(tokens)
    assert run_process_tokens_s2(regenerated) is None
