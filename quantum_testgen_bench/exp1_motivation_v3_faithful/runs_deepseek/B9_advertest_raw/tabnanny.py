# === Segment 0 ===
import io
import os
import sys
import tokenize
import pytest
import tabnanny

def test_nannynag_init_and_getters_s0_1():
    nag = tabnanny.NannyNag(42, 'some message', '    x = 1\n')
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'some message'
    assert nag.get_line() == '    x = 1\n'

def test_nannynag_is_exception_s0_2():
    nag = tabnanny.NannyNag(1, 'm', 'l')
    assert isinstance(nag, Exception)

def test_whitespace_empty_s0_3():
    ws = tabnanny.Whitespace('')
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 0

def test_whitespace_only_spaces_s0_4():
    ws = tabnanny.Whitespace('    ')
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 4

def test_whitespace_only_tabs_s0_5():
    ws = tabnanny.Whitespace('\t\t')
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.is_simple is True

def test_whitespace_mixed_simple_s0_6():
    ws = tabnanny.Whitespace(' \t')
    assert ws.n == 2
    assert ws.nt == 1
    assert ws.is_simple is False

def test_whitespace_mixed_complex_s0_7():
    ws = tabnanny.Whitespace(' \t \t')
    assert ws.n == 4
    assert ws.nt == 2
    assert ws.is_simple is False

def test_whitespace_stops_at_non_whitespace_s0_8():
    ws = tabnanny.Whitespace('  x')
    assert ws.n == 2
    assert ws.nt == 0

def test_whitespace_indent_level_tabsize_1_s0_9():
    ws = tabnanny.Whitespace('    ')
    assert ws.indent_level(1) == 4

def test_whitespace_indent_level_tabsize_4_s0_10():
    ws = tabnanny.Whitespace('    ')
    assert ws.indent_level(4) == 4

def test_whitespace_indent_level_tab_s0_11():
    ws = tabnanny.Whitespace('\t')
    assert ws.indent_level(8) == 8
    assert ws.indent_level(4) == 4

def test_whitespace_equal_same_s0_12():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('    ')
    assert a.equal(b) is True

def test_whitespace_equal_different_s0_13():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('  ')
    assert a.equal(b) is False

def test_whitespace_not_equal_witness_s0_14():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('  ')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for ts, ai, bi in witness:
        assert ai != bi

def test_whitespace_less_simple_s0_15():
    a = tabnanny.Whitespace('  ')
    b = tabnanny.Whitespace('    ')
    assert a.less(b) is True
    assert b.less(a) is False

def test_whitespace_less_equal_returns_false_s0_16():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('    ')
    assert a.less(b) is False

def test_whitespace_less_complex_s0_17():
    a = tabnanny.Whitespace('  ')
    b = tabnanny.Whitespace('    ')
    assert a.less(b) is True

def test_whitespace_not_less_witness_s0_18():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('  ')
    witness = a.not_less_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for ts, ai, bi in witness:
        assert ai >= bi

def test_format_witnesses_single_s0_19():
    result = tabnanny.format_witnesses([(4, 4, 2)])
    assert result == 'at tab size 4'

def test_format_witnesses_multiple_s0_20():
    result = tabnanny.format_witnesses([(4, 4, 2), (8, 8, 4)])
    assert result == 'at tab sizes 4, 8'

def _tokens_from_source(source):
    return list(tokenize.generate_tokens(io.StringIO(source).readline))

def _make_token(type_, string, start, end, line):
    return (type_, string, start, end, line)

def test_process_tokens_clean_source_s0_21():
    tokens = _tokens_from_source('x = 1\n')
    tabnanny.process_tokens(iter(tokens))

def test_process_tokens_clean_indented_s0_22():
    source = 'if True:\n    x = 1\n'
    tokens = _tokens_from_source(source)
    tabnanny.process_tokens(iter(tokens))

def test_process_tokens_ambiguous_indent_raises_nannynag_s0_23():
    INDENT = tokenize.INDENT
    DEDENT = tokenize.DEDENT
    NEWLINE = tokenize.NEWLINE
    NAME = tokenize.NAME
    OP = tokenize.OP
    NUMBER = tokenize.NUMBER
    tokens = [_make_token(NAME, 'if', (1, 0), (1, 2), 'if True:\n'), _make_token(NAME, 'True', (1, 3), (1, 7), 'if True:\n'), _make_token(OP, ':', (1, 7), (1, 8), 'if True:\n'), _make_token(NEWLINE, '\n', (1, 8), (1, 9), 'if True:\n'), _make_token(INDENT, '\t', (2, 0), (2, 1), '\tx = 1\n'), _make_token(NAME, 'x', (2, 1), (2, 2), '\tx = 1\n'), _make_token(OP, '=', (2, 3), (2, 4), '\tx = 1\n'), _make_token(NUMBER, '1', (2, 5), (2, 6), '\tx = 1\n'), _make_token(NEWLINE, '\n', (2, 6), (2, 7), '\tx = 1\n'), _make_token(INDENT, '        ', (3, 0), (3, 8), '        y = 2\n'), _make_token(NAME, 'y', (3, 8), (3, 9), '        y = 2\n'), _make_token(OP, '=', (3, 10), (3, 11), '        y = 2\n'), _make_token(NUMBER, '2', (3, 12), (3, 13), '        y = 2\n'), _make_token(NEWLINE, '\n', (3, 13), (3, 14), '        y = 2\n'), _make_token(DEDENT, '', (4, 0), (4, 0), ''), _make_token(DEDENT, '', (4, 0), (4, 0), '')]
    with pytest.raises(tabnanny.NannyNag):
        tabnanny.process_tokens(iter(tokens))

def test_process_tokens_indent_not_greater_raises_s0_24():
    source = 'if True:\n    x = 1\n    y = 2\n'
    tokens = _tokens_from_source(source)
    tabnanny.process_tokens(iter(tokens))

def test_process_tokens_indent_not_equal_raises_s0_25():
    INDENT = tokenize.INDENT
    DEDENT = tokenize.DEDENT
    NEWLINE = tokenize.NEWLINE
    NAME = tokenize.NAME
    OP = tokenize.OP
    NUMBER = tokenize.NUMBER
    tokens = [_make_token(NAME, 'if', (1, 0), (1, 2), 'if True:\n'), _make_token(NAME, 'True', (1, 3), (1, 7), 'if True:\n'), _make_token(OP, ':', (1, 7), (1, 8), 'if True:\n'), _make_token(NEWLINE, '\n', (1, 8), (1, 9), 'if True:\n'), _make_token(INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _make_token(NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _make_token(OP, '=', (2, 6), (2, 7), '    x = 1\n'), _make_token(NUMBER, '1', (2, 8), (2, 9), '    x = 1\n'), _make_token(NEWLINE, '\n', (2, 9), (2, 10), '    x = 1\n'), _make_token(NAME, 'y', (3, 2), (3, 3), '  y = 2\n'), _make_token(OP, '=', (3, 4), (3, 5), '  y = 2\n'), _make_token(NUMBER, '2', (3, 6), (3, 7), '  y = 2\n'), _make_token(NEWLINE, '\n', (3, 7), (3, 8), '  y = 2\n'), _make_token(DEDENT, '', (4, 0), (4, 0), '')]
    with pytest.raises(tabnanny.NannyNag):
        tabnanny.process_tokens(iter(tokens))

def test_process_tokens_comment_and_nl_are_junk_s0_26():
    source = 'if True:\n    x = 1\n    # comment\n    y = 2\n'
    tokens = _tokens_from_source(source)
    tabnanny.process_tokens(iter(tokens))

def test_process_tokens_empty_s0_27():
    tokens = _tokens_from_source('')
    tabnanny.process_tokens(iter(tokens))

def test_process_tokens_only_comment_s0_28():
    tokens = _tokens_from_source('# just a comment\n')
    tabnanny.process_tokens(iter(tokens))

def test_check_clean_file_s0_29(tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    tabnanny.check(str(p))

def test_check_file_with_ambiguous_indent_s0_30(tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_check_nonexistent_file_s0_31(capsys):
    with pytest.raises(SystemExit):
        tabnanny.check('/nonexistent/path/does/not/exist.py')

def test_check_directory_s0_32(tmp_path):
    d = tmp_path / 'subdir'
    d.mkdir()
    (d / 'a.py').write_text('x = 1\n')
    (d / 'b.py').write_text('y = 2\n')
    (d / 'notpython.txt').write_text('not python\n')
    tabnanny.check(str(d))

def test_check_directory_with_bad_file_s0_33(tmp_path, capsys):
    d = tmp_path / 'subdir'
    d.mkdir()
    (d / 'bad.py').write_text('if True:\n\tx = 1\n        y = 2\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(d))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_check_syntax_error_file_s0_34(tmp_path, capsys):
    p = tmp_path / 'syntaxerr.py'
    p.write_text('def f(:\n    pass\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))

def test_check_token_error_file_s0_35(tmp_path, capsys):
    p = tmp_path / 'tokenerr.py'
    p.write_text('x = (1,\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))

def test_check_verbose_output_s0_36(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 2)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'checking' in captured.out
    assert 'Clean bill of health' in captured.out

def test_check_verbose_bad_file_s0_37(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_check_filename_only_s0_38(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    with pytest.raises(SystemExit):
        tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_errprint_exits_s0_39(capsys):
    with pytest.raises(SystemExit) as exc_info:
        tabnanny.errprint('error message')
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert 'error message' in captured.err

def test_errprint_multiple_args_s0_40(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('a', 'b', 'c')
    captured = capsys.readouterr()
    assert 'a b c' in captured.err

def test_main_no_args_s0_41(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert 'Usage' in captured.err

def test_main_clean_file_s0_42(monkeypatch, tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', str(p)])
    tabnanny.main()

def test_main_bad_file_s0_43(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', str(p)])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_main_verbose_flag_s0_44(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-v', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_main_quiet_flag_s0_45(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-q', str(p)])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert 'bad.py' in captured.err

def test_main_invalid_option_s0_46(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-z'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert captured.err != ''

# === Segment 1 ===
import sys
import tabnanny

def test_main_verbose_flag_increments_verbose_s1_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-v', '-v', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'checking' in captured.out
    assert 'Clean bill of health' in captured.out

# === Segment 2 ===
import sys
import tabnanny

def test_check_verbose_one_does_not_print_checking_s2_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'checking' not in captured.out
    assert 'Clean bill of health' in captured.out

# === Segment 3 ===
import sys
import tabnanny

def test_check_verbose_one_does_not_print_checking_s3_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert 'checking' not in captured.out
    assert 'Clean bill of health' in captured.out

# === Segment 4 ===
import sys
import tabnanny

def test_check_bad_file_with_space_in_name_quotes_filename_s4_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad file.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    tabnanny.check(str(p))
    captured = capsys.readouterr()
    assert '"' + str(p) + '"' in captured.out

# === Segment 5 ===
import tabnanny

def test_whitespace_count_increments_for_tabs_s5_1():
    ws = tabnanny.Whitespace(' \t')
    count, trailing = ws.norm
    assert count == (0, 1)
    assert trailing == 0
    assert ws.indent_level(8) == 8

# === Segment 6 ===
import tabnanny

def test_longest_run_of_spaces_with_trailing_spaces_s6_1():
    ws = tabnanny.Whitespace(' \t ')
    assert ws.longest_run_of_spaces() == 1

# === Segment 7 ===
import tabnanny

def test_indent_level_with_multiple_tabs_at_same_position_s7_1():
    ws = tabnanny.Whitespace('  \t')
    assert ws.indent_level(1) == 3

# === Segment 8 ===
import tabnanny

def test_less_with_equal_indent_levels_at_some_tabsize_s8_1():
    self_ws = tabnanny.Whitespace(' \t')
    other_ws = tabnanny.Whitespace('  \t')
    assert self_ws.less(other_ws) is False

# === Segment 9 ===
import sys
import tabnanny

def test_main_quiet_flag_increments_filename_only_s9_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-q', str(p)])
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out.strip() == str(p)

# === Segment 10 ===
import sys
import tabnanny

def test_main_global_os_not_shadowed_s10_1(monkeypatch, tmp_path, capsys):
    import types
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', str(p)])
    os_before = tabnanny.os
    tabnanny.main()
    code = tabnanny.main.__code__
    assert 'os' not in code.co_names, "main() should not reference the global name 'os'"

# === Segment 11 ===
import sys
import tabnanny

def test_main_q_increments_filename_only_s11_1(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-q', str(p)])
    tabnanny.main()
    assert tabnanny.filename_only == 1

# === Segment 12 ===
import sys
import tabnanny

def test_main_q_increments_filename_only_by_one_s12_1(monkeypatch, tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-q', str(p)])
    tabnanny.main()
    assert tabnanny.filename_only == 1

# === Segment 13 ===
import sys
import tabnanny

def test_main_q_increments_filename_only_from_nonzero_s13_1(monkeypatch, tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 5)
    monkeypatch.setattr(sys, 'argv', ['tabnanny.py', '-q', str(p)])
    tabnanny.main()
    assert tabnanny.filename_only == 6

# === Segment 14 ===
import sys
import tabnanny

def test_check_directory_verbose_listing_goes_to_stdout_s14_1(monkeypatch, tmp_path, capsys):
    d = tmp_path / 'subdir'
    d.mkdir()
    (d / 'clean.py').write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(d))
    captured = capsys.readouterr()
    assert 'listing directory' in captured.out
    assert 'listing directory' not in captured.err

# === Segment 15 ===
import sys
import tabnanny

def test_check_directory_verbose_listing_no_trailing_newline_s15_1(monkeypatch, tmp_path, capsys):
    d = tmp_path / 'subdir'
    d.mkdir()
    (d / 'clean.py').write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(d))
    captured = capsys.readouterr()
    assert 'listing directory\n' in captured.out

# === Segment 16 ===
import sys
import tabnanny

def test_check_directory_verbose_listing_flush_kwarg_s16_1(monkeypatch, tmp_path, capsys):
    d = tmp_path / 'subdir'
    d.mkdir()
    (d / 'clean.py').write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    calls = []
    real_print = print

    def spy_print(*args, **kwargs):
        calls.append((args, kwargs))
        return real_print(*args, **kwargs)
    monkeypatch.setattr('builtins.print', spy_print)
    tabnanny.check(str(d))
    listing_calls = [(args, kwargs) for args, kwargs in calls if args and 'listing directory' in str(args[0])]
    assert listing_calls, "expected a 'listing directory' print call"
    args, kwargs = listing_calls[0]
    assert 'flush' not in kwargs

# === Segment 17 ===
import os
import sys
import tabnanny

def test_check_io_error_does_not_continue_to_process_tokens_s17_1(monkeypatch, tmp_path, capsys):
    missing = tmp_path / 'does_not_exist.py'

    def fake_open(file):
        raise OSError('boom')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    called = []
    real_process_tokens = tabnanny.process_tokens

    def spy_process_tokens(tokens):
        called.append(True)
        return real_process_tokens(tokens)
    monkeypatch.setattr(tabnanny, 'process_tokens', spy_process_tokens)
    try:
        tabnanny.check(str(missing))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err
    assert called == []

# === Segment 18 ===
import tabnanny

def test_check_io_error_returns_instead_of_raising_s18_1(monkeypatch, tmp_path, capsys):
    missing = tmp_path / 'does_not_exist.py'

    def fake_open(file):
        raise OSError('boom')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    raised = None
    try:
        tabnanny.check(str(missing))
    except SystemExit:
        pass
    except OSError as e:
        raised = e
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err
    assert raised is None, 'check() should return, not re-raise the OSError'

# === Segment 19 ===
import tabnanny

def test_check_io_error_returns_none_s19_1(monkeypatch, tmp_path, capsys):
    import dis
    instructions = list(dis.get_instructions(tabnanny.check))
    io_err_idx = None
    for i, instr in enumerate(instructions):
        if instr.opname == 'LOAD_CONST' and isinstance(instr.argval, str) and ('I/O Error' in instr.argval):
            io_err_idx = i
            break
    assert io_err_idx is not None, 'could not find I/O Error constant'
    ret_idx = None
    for j in range(io_err_idx, len(instructions)):
        if instructions[j].opname == 'RETURN_VALUE':
            ret_idx = j
            break
    assert ret_idx is not None, 'could not find RETURN_VALUE after I/O error'
    prev = instructions[ret_idx - 1]
    is_explicit_none = prev.opname == 'LOAD_CONST' and prev.argval is None
    assert not is_explicit_none, 'check() should use a bare `return` after an I/O error, not `return None`'

# === Segment 20 ===
import tabnanny

def test_check_io_error_does_not_propagate_oserror_s20_1(monkeypatch, tmp_path, capsys):
    missing = tmp_path / 'does_not_exist.py'

    def fake_open(file):
        raise OSError('boom')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    raised_oserror = None
    try:
        tabnanny.check(str(missing))
    except SystemExit:
        pass
    except OSError as e:
        raised_oserror = e
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err
    assert raised_oserror is None, 'check() should return after an I/O error, not re-raise the OSError'

# === Segment 21 ===
import tabnanny

def test_check_io_error_returns_none_value_s21_1(monkeypatch, tmp_path, capsys):
    missing = tmp_path / 'does_not_exist.py'

    def fake_open(file):
        raise OSError('boom')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    result = 'sentinel'
    try:
        result = tabnanny.check(str(missing))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err
    import dis
    instructions = list(dis.get_instructions(tabnanny.check))
    io_err_idx = None
    for i, instr in enumerate(instructions):
        if instr.opname == 'LOAD_CONST' and isinstance(instr.argval, str) and ('I/O Error' in instr.argval):
            io_err_idx = i
            break
    assert io_err_idx is not None, 'could not find I/O Error constant'
    ret_idx = None
    for j in range(io_err_idx, len(instructions)):
        if instructions[j].opname == 'RETURN_VALUE':
            ret_idx = j
            break
    assert ret_idx is not None, 'could not find RETURN_VALUE after I/O error'
    prev = instructions[ret_idx - 1]
    is_return_zero = prev.opname == 'LOAD_CONST' and prev.argval == 0
    assert not is_return_zero, 'check() should use a bare `return` after an I/O error, not `return 0`'

# === Segment 22 ===
import tabnanny
import tokenize

def test_check_indentation_error_uses_msg_s22_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'bad_indent.py'
    bad.write_text('if True:\n    pass\n  pass\n')

    def fake_process_tokens(tokens):
        raise IndentationError('unexpected indent')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    raised = None
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    except Exception as e:
        raised = e
    captured = capsys.readouterr()
    assert raised is None, 'check() should report the IndentationError via errprint, not raise %r' % (raised,)
    assert 'Indentation Error' in captured.err
    assert 'unexpected indent' in captured.err, 'the IndentationError message should be included in the output'

# === Segment 23 ===
import tabnanny

def test_check_indentation_error_argument_order_s23_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'DISTINCTIVE_FILE_NAME.py'
    bad.write_text('if True:\n    pass\n  pass\n')

    def fake_process_tokens(tokens):
        raise IndentationError('DISTINCTIVE_EXCEPTION_MESSAGE')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    err = captured.err
    file_pos = err.find('DISTINCTIVE_FILE_NAME.py')
    msg_pos = err.find('DISTINCTIVE_EXCEPTION_MESSAGE')
    assert file_pos != -1, 'file name should appear in stderr: %r' % err
    assert msg_pos != -1, 'exception message should appear in stderr: %r' % err
    assert file_pos < msg_pos, 'file name should appear before the exception message in the Indentation Error report; got stderr=%r' % err

# === Segment 24 ===
import tabnanny

def test_check_indentation_error_uses_str_not_repr_s24_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'bad_indent_repr.py'
    bad.write_text('if True:\n    pass\n  pass\n')

    def fake_process_tokens(tokens):
        raise IndentationError('DISTINCTIVE_INDENT_MSG')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    err = captured.err
    assert 'DISTINCTIVE_INDENT_MSG' in err, 'the IndentationError message should appear in stderr: %r' % err
    assert "IndentationError('DISTINCTIVE_INDENT_MSG')" not in err, 'the IndentationError should be formatted with str(), not repr(); got stderr=%r' % err

# === Segment 25 ===
import tabnanny

def test_check_syntax_error_reports_message_s25_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'bad_syntax.py'
    bad.write_text('this is not valid python !!!\n')

    def fake_process_tokens(tokens):
        raise SyntaxError('DISTINCTIVE_SYNTAX_MSG')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    err = captured.err
    assert 'Syntax Error' in err, 'check() should report the SyntaxError via errprint; got stderr=%r' % err
    assert 'DISTINCTIVE_SYNTAX_MSG' in err, 'the SyntaxError message should be included in the output; got stderr=%r' % err

# === Segment 26 ===
import tabnanny

def test_check_syntax_error_uses_str_not_repr_s26_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'bad_syntax_repr.py'
    bad.write_text('this is not valid python !!!\n')

    def fake_process_tokens(tokens):
        raise SyntaxError('DISTINCTIVE_SYNTAX_MSG')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    err = captured.err
    assert 'DISTINCTIVE_SYNTAX_MSG' in err, 'the SyntaxError message should appear in stderr: %r' % err
    assert "SyntaxError('DISTINCTIVE_SYNTAX_MSG')" not in err, 'the SyntaxError should be formatted with str(), not repr(); got stderr=%r' % err

# === Segment 27 ===
import tabnanny

def test_check_syntax_error_str_not_repr_s27_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / 'bad_syntax_repr.py'
    bad.write_text('this is not valid python !!!\n')

    def fake_process_tokens(tokens):
        raise SyntaxError('DISTINCTIVE_SYNTAX_MSG')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    try:
        tabnanny.check(str(bad))
    except SystemExit:
        pass
    captured = capsys.readouterr()
    err = captured.err
    assert 'DISTINCTIVE_SYNTAX_MSG' in err, 'the SyntaxError message should appear in stderr: %r' % err
    assert "SyntaxError('DISTINCTIVE_SYNTAX_MSG')" not in err, 'the SyntaxError should be formatted with str(), not repr(); got stderr=%r' % err

# === Segment 28 ===
import tabnanny

def test_main_does_not_rebind_os_global_s28_1(monkeypatch):
    import dis
    code = tabnanny.main.__code__
    import inspect
    src = inspect.getsource(tabnanny.main)
    assert 'global verbose, filename_only' in src, 'main() should declare only verbose and filename_only as global; got source:\n%s' % src
    assert 'global verbose, filename_only, os' not in src, 'main() must not declare os as global'

# === Segment 29 ===
def test_check_returns_after_io_error_s29_1(tmp_path, capsys, monkeypatch):
    import tokenize
    import tabnanny
    import pytest

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    with pytest.raises(SystemExit) as exc_info:
        tabnanny.check(str(fake_file))
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err

# === Segment 30 ===
def test_check_returns_after_io_error_when_errprint_does_not_exit_s30_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 31 ===
def test_check_io_error_handler_uses_bare_return_s31_1():
    import inspect
    import tabnanny
    src = inspect.getsource(tabnanny.check)
    lines = src.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if 'except OSError' in line:
            idx = i
            break
    assert idx is not None, "expected an 'except OSError' handler in check()"
    handler_body = lines[idx + 1:idx + 5]
    stripped = [ln.strip() for ln in handler_body]
    assert 'return' in stripped, "check()'s OSError handler should contain a bare 'return'; got handler body: %r" % (handler_body,)
    assert 'return None' not in stripped, "check()'s OSError handler must use a bare 'return', not 'return None'"

# === Segment 32 ===
def test_check_io_error_handler_returns_none_not_one_s32_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 33 ===
def test_check_io_error_handler_returns_none_not_false_s33_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert result is not False, "check()'s OSError handler must not return False"
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 34 ===
def test_check_io_error_handler_raises_not_returns_s34_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 35 ===
def test_check_io_error_handler_returns_none_not_zero_s35_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert result is not 0, "check()'s OSError handler must not return 0"
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 36 ===
def test_check_io_error_handler_returns_none_not_pass_s36_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 37 ===
def test_check_io_error_handler_returns_none_not_one_s37_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert result != 1, "check()'s OSError handler must not return 1"
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 38 ===
def test_check_io_error_handler_returns_none_not_false_s38_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_open(filename):
        raise OSError('simulated I/O error')
    monkeypatch.setattr(tabnanny.tokenize, 'open', fake_open)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s OSError handler should return None (bare return), but returned %r" % (result,)
    assert result is not False, "check()'s OSError handler must not return False"
    assert len(calls) == 1
    assert 'I/O Error' in calls[0][0]

# === Segment 39 ===
def test_check_indentation_error_handler_returns_none_s39_1(tmp_path, monkeypatch):
    import tabnanny
    import io
    import contextlib

    def fake_process_tokens(tokens):
        raise IndentationError('simulated indentation error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s IndentationError handler should return None (bare return), but returned %r" % (result,)
    assert len(calls) == 1
    assert 'Indentation Error' in calls[0][0]
    assert 'Clean bill of health' not in buf.getvalue(), 'check() must return early on IndentationError; the mutant falls through and prints the clean-bill message'

# === Segment 40 ===
def test_check_syntax_error_handler_returns_none_s40_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_process_tokens(tokens):
        raise SyntaxError('simulated syntax error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s SyntaxError handler should return None (bare return), but returned %r" % (result,)
    assert result != 1, "check()'s SyntaxError handler must not return 1"
    assert len(calls) == 1
    assert 'Syntax Error' in calls[0][0]

# === Segment 41 ===
def test_check_indentation_error_handler_returns_none_s41_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_process_tokens(tokens):
        raise IndentationError('simulated indentation error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s IndentationError handler should return None (bare return), but returned %r" % (result,)
    assert result is not False, "check()'s IndentationError handler must not return False"
    assert len(calls) == 1
    assert 'Indentation Error' in calls[0][0]

# === Segment 42 ===
def test_check_syntax_error_uses_str_of_msg_once_s42_1(tmp_path, monkeypatch):
    import tabnanny

    class WeirdStr(str):

        def __str__(self):
            return 'MUTATED_STR'

    class WeirdSyntaxError(SyntaxError):

        def __str__(self):
            return WeirdStr('ORIGINAL_STR')

    def fake_process_tokens(tokens):
        raise WeirdSyntaxError('ignored')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    tabnanny.check(str(fake_file))
    assert len(calls) == 1
    formatted = calls[0][0]
    assert 'ORIGINAL_STR' in formatted, 'errprint should format msg with percent-s (calling str once), got: ' + repr(formatted)
    assert 'MUTATED_STR' not in formatted, 'errprint must not call str() on msg before percent-s formatting; got: ' + repr(formatted)

# === Segment 43 ===
def test_check_syntax_error_handler_returns_none_s43_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_process_tokens(tokens):
        raise SyntaxError('simulated syntax error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    monkeypatch.setattr(tabnanny, 'verbose', 2)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    import io
    import contextlib
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        result = tabnanny.check(str(fake_file))
    output = captured.getvalue()
    assert result is None, "check()'s SyntaxError handler should return None (bare return), but returned %r" % (result,)
    assert 'Clean bill of health' not in output, "check() must return immediately after the SyntaxError handler; the mutant's `pass` allows execution to continue and print 'Clean bill of health'.  Captured output: %r" % (output,)
    assert len(calls) == 1
    assert 'Syntax Error' in calls[0][0]

# === Segment 44 ===
def test_check_syntax_error_handler_returns_none_not_one_s44_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_process_tokens(tokens):
        raise SyntaxError('simulated syntax error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s SyntaxError handler should return None (bare return), but returned %r" % (result,)
    assert result != 1, "check()'s SyntaxError handler must not return 1"
    assert len(calls) == 1
    assert 'Syntax Error' in calls[0][0]

# === Segment 45 ===
def test_check_syntax_error_handler_returns_none_not_false_s45_1(tmp_path, monkeypatch):
    import tabnanny

    def fake_process_tokens(tokens):
        raise SyntaxError('simulated syntax error')
    monkeypatch.setattr(tabnanny, 'process_tokens', fake_process_tokens)
    calls = []

    def fake_errprint(*args):
        calls.append(args)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    fake_file = tmp_path / 'somefile.py'
    fake_file.write_text('x = 1\n')
    result = tabnanny.check(str(fake_file))
    assert result is None, "check()'s SyntaxError handler should return None (bare return), but returned %r" % (result,)
    assert result is not False, "check()'s SyntaxError handler must not return False"
    assert len(calls) == 1
    assert 'Syntax Error' in calls[0][0]

# === Segment 46 ===
def test_main_is_invoked_when_run_as_script_s46_1():
    import subprocess
    import sys
    import os
    import tabnanny
    tabnanny_path = os.path.join(os.path.dirname(os.path.abspath(tabnanny.__file__)), 'tabnanny.py')
    proc = subprocess.run([sys.executable, tabnanny_path], capture_output=True, text=True)
    assert proc.returncode == 1, 'Running tabnanny as a script with no args should call main(), which errprints usage and exits with status 1.  Got returncode=%r, stdout=%r, stderr=%r' % (proc.returncode, proc.stdout, proc.stderr)
    assert 'Usage:' in proc.stderr, 'main() should print a usage message to stderr.  Got stderr=%r' % (proc.stderr,)

# === Segment 47 ===
def test_main_call_at_module_level_is_not_systemexit_s47_1():
    import subprocess
    import sys
    import os
    import tabnanny
    tabnanny_path = os.path.join(os.path.dirname(os.path.abspath(tabnanny.__file__)), 'tabnanny.py')
    code = "import runpy, sys\nsys.argv = ['tabnanny']\ntry:\n    runpy.run_path(%r, run_name='__main__')\nexcept SystemExit as e:\n    print('EXITCODE=%%r' %% (e.code,))\n    sys.exit(0)\nprint('NO_EXIT')\n" % tabnanny_path
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert 'EXITCODE=1' in proc.stdout, 'Running tabnanny as __main__ with no args should call main(), which errprints usage and exits with code 1.  Got stdout=%r, stderr=%r' % (proc.stdout, proc.stderr)
