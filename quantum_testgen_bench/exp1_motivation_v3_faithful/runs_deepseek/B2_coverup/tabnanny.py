# === Segment 0 ===
import os
import tokenize
import pytest
import tabnanny

def test_check_directory_recursion_s0_1(tmp_path, monkeypatch, capsys):
    subdir = tmp_path / 'sub'
    subdir.mkdir()
    pyfile = subdir / 'good.py'
    pyfile.write_text('x = 1\n')
    other = tmp_path / 'notpy.txt'
    other.write_text('hello\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(tmp_path))
    out = capsys.readouterr().out
    assert 'listing directory' in out
    assert 'Clean bill of health' in out

def test_check_directory_skips_symlink_s0_2(tmp_path, monkeypatch):
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'good.py').write_text('x = 1\n')
    link = tmp_path / 'link'
    try:
        os.symlink(str(real), str(link))
    except (OSError, NotImplementedError):
        pytest.skip('symlinks not supported')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    tabnanny.check(str(link))

def test_check_io_error_s0_3(tmp_path, monkeypatch, capsys):
    missing = tmp_path / 'does_not_exist.py'
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a, **k: print(*a))
    tabnanny.check(str(missing))
    out = capsys.readouterr().out
    assert 'I/O Error' in out

def test_check_verbose_gt_one_s0_4(tmp_path, monkeypatch, capsys):
    good = tmp_path / 'good.py'
    good.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 2)
    tabnanny.check(str(good))
    out = capsys.readouterr().out
    assert 'checking' in out
    assert 'Clean bill of health' in out

def test_check_token_error_s0_5(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('x = (1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a, **k: print(*a))
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert 'Token Error' in out

def test_check_indentation_error_s0_6(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('if 1:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a, **k: print(*a))
    monkeypatch.setattr(tabnanny, 'process_tokens', _raise_indentation_error)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert 'Indentation Error' in out

def _raise_indentation_error(tokens):
    raise IndentationError('boom')

def test_check_syntax_error_s0_7(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('x = 1\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a, **k: print(*a))
    monkeypatch.setattr(tabnanny, 'process_tokens', _raise_syntax_error)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert 'Syntax Error' in out

def _raise_syntax_error(tokens):
    raise SyntaxError('boom')

def test_check_nanny_nag_verbose_s0_8(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('if 1:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert 'trouble in tab city' in out
    assert 'offending line' in out

def test_check_nanny_nag_quiet_filename_only_s0_9(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('if 1:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert str(bad) in out

def test_check_nanny_nag_quiet_full_s0_10(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad.py'
    bad.write_text('if 1:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert str(bad) in out

def test_check_nanny_nag_quiet_space_in_name_s0_11(tmp_path, monkeypatch, capsys):
    bad = tmp_path / 'bad file.py'
    bad.write_text('if 1:\n\tx = 1\n        y = 2\n')
    monkeypatch.setattr(tabnanny, 'verbose', 0)
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    tabnanny.check(str(bad))
    out = capsys.readouterr().out
    assert '"' + str(bad) + '"' in out

# === Segment 1 ===
import sys
import pytest
import tabnanny

def test_main_getopt_error_s1_1(monkeypatch):
    """Cover lines 45-47: getopt raises error -> errprint called."""
    errors = []
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a: errors.append(a))
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-x'])
    with pytest.raises(UnboundLocalError):
        tabnanny.main()
    assert errors, 'errprint should have been called on getopt error'

def test_main_no_args_s1_2(monkeypatch):
    """Cover lines 48-54: no args -> usage error."""
    errors = []
    monkeypatch.setattr(tabnanny, 'errprint', lambda *a: errors.append(a))
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    tabnanny.main()
    assert errors, 'errprint should have been called for missing args'

def test_main_quiet_verbose_and_check_s1_3(monkeypatch):
    """Cover lines 48-56: -q, -v options and check() call."""
    checked = []
    monkeypatch.setattr(tabnanny, 'check', lambda arg: checked.append(arg))
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', '-v', 'somefile'])
    old_verbose = tabnanny.verbose
    old_filename_only = tabnanny.filename_only
    try:
        tabnanny.main()
        assert checked == ['somefile']
        assert tabnanny.verbose == old_verbose + 1
        assert tabnanny.filename_only == old_filename_only + 1
    finally:
        tabnanny.verbose = old_verbose
        tabnanny.filename_only = old_filename_only

# === Segment 2 ===
import tabnanny

def test_less_returns_false_when_n_ge_other_n_s2_1():
    a = tabnanny.Whitespace('  ')
    b = tabnanny.Whitespace(' ')
    assert a.n >= b.n
    assert a.less(b) is False

def test_less_returns_false_via_indent_level_loop_s2_2():
    a = tabnanny.Whitespace(' \t\t')
    b = tabnanny.Whitespace('  \t  ')
    assert a.n < b.n
    assert not (a.is_simple and b.is_simple)
    n = max(a.longest_run_of_spaces(), b.longest_run_of_spaces()) + 1
    assert n >= 3
    assert any((a.indent_level(ts) >= b.indent_level(ts) for ts in range(2, n + 1)))
    assert a.less(b) is False

def test_less_returns_true_when_all_indent_levels_smaller_s2_3():
    a = tabnanny.Whitespace(' \t ')
    b = tabnanny.Whitespace('  \t  ')
    assert a.n < b.n
    assert not (a.is_simple and b.is_simple)
    n = max(a.longest_run_of_spaces(), b.longest_run_of_spaces()) + 1
    assert all((a.indent_level(ts) < b.indent_level(ts) for ts in range(2, n + 1)))
    assert a.less(b) is True

# === Segment 3 ===
import tabnanny

def test_not_equal_witness_returns_differences_s3_1():
    a = tabnanny.Whitespace(' \t')
    b = tabnanny.Whitespace('\t ')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for entry in witness:
        assert len(entry) == 3
        ts, a_level, b_level = entry
        assert a_level != b_level
        assert a_level == a.indent_level(ts)
        assert b_level == b.indent_level(ts)
    n = max(a.longest_run_of_spaces(), b.longest_run_of_spaces()) + 1
    expected = [(ts, a.indent_level(ts), b.indent_level(ts)) for ts in range(1, n + 1) if a.indent_level(ts) != b.indent_level(ts)]
    assert witness == expected

def test_not_equal_witness_empty_when_equal_s3_2():
    a = tabnanny.Whitespace('    ')
    b = tabnanny.Whitespace('    ')
    witness = a.not_equal_witness(b)
    assert witness == []

def test_not_equal_witness_loop_body_executes_s3_3():
    a = tabnanny.Whitespace('\t')
    b = tabnanny.Whitespace(' ')
    witness = a.not_equal_witness(b)
    assert len(witness) > 0
    for ts, a_level, b_level in witness:
        assert a_level == a.indent_level(ts)
        assert b_level == b.indent_level(ts)
        assert a_level != b_level

# === Segment 4 ===
import tabnanny

def test_not_less_witness_executes_all_lines_s4_1():
    ws1 = tabnanny.Whitespace(' \t')
    ws2 = tabnanny.Whitespace('\t ')
    result = ws1.not_less_witness(ws2)
    assert isinstance(result, list)
    n = max(ws1.longest_run_of_spaces(), ws2.longest_run_of_spaces()) + 1
    expected = []
    for ts in range(1, n + 1):
        if ws1.indent_level(ts) >= ws2.indent_level(ts):
            expected.append((ts, ws1.indent_level(ts), ws2.indent_level(ts)))
    assert result == expected
    assert n > 1
    assert len(result) >= 1
    for ts, self_level, other_level in result:
        assert self_level >= other_level

def test_not_less_witness_empty_result_branch_s4_2():
    ws_self = tabnanny.Whitespace('')
    ws_other = tabnanny.Whitespace('\t\t\t')
    result = ws_self.not_less_witness(ws_other)
    assert result == []
    n = max(ws_self.longest_run_of_spaces(), ws_other.longest_run_of_spaces()) + 1
    for ts in range(1, n + 1):
        assert ws_self.indent_level(ts) < ws_other.indent_level(ts)

# === Segment 5 ===
import sys
import pytest
import tabnanny

def test_errprint_writes_args_and_exits_s5_1(monkeypatch):
    captured = []

    class FakeStderr:

        def write(self, s):
            captured.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('hello', 'world', 42)
    assert excinfo.value.code == 1
    assert ''.join(captured) == 'hello world 42\n'

def test_errprint_single_arg_s5_2(monkeypatch):
    captured = []

    class FakeStderr:

        def write(self, s):
            captured.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('only')
    assert excinfo.value.code == 1
    assert ''.join(captured) == 'only\n'

def test_errprint_no_args_s5_3(monkeypatch):
    captured = []

    class FakeStderr:

        def write(self, s):
            captured.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint()
    assert excinfo.value.code == 1
    assert ''.join(captured) == '\n'

# === Segment 6 ===
import tabnanny

def test_format_witnesses_single_s6_1():
    w = [(8, 1)]
    result = tabnanny.format_witnesses(w)
    assert result == 'at tab size 8'

def test_format_witnesses_multiple_s6_2():
    w = [(8, 1), (4, 2)]
    result = tabnanny.format_witnesses(w)
    assert result == 'at tab sizes 8, 4'

# === Segment 7 ===
import tokenize
import pytest
import tabnanny

def _tok(type_, string, start, end, line):
    return tokenize.TokenInfo(type_, string, start, end, line)

def test_indent_not_greater_raises_nanny_nag_s7_1():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '', (2, 0), (2, 0), 'x = 1\n'), _tok(tokenize.NAME, 'x', (2, 0), (2, 1), 'x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 5), (2, 6), 'x = 1\n')]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(tokens))
    nag = excinfo.value
    assert nag.get_lineno() == 2
    assert nag.get_msg().startswith('indent not greater e.g. ')
    assert nag.get_line() == 'x = 1\n'

def test_dedent_updates_check_equal_and_pops_indents_s7_2():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _tok(tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 9), (2, 10), '    x = 1\n'), _tok(tokenize.DEDENT, '', (3, 0), (3, 0), 'y = 2\n'), _tok(tokenize.NAME, 'y', (3, 0), (3, 1), 'y = 2\n'), _tok(tokenize.NEWLINE, '\n', (3, 5), (3, 6), 'y = 2\n')]
    tabnanny.process_tokens(iter(tokens))

def test_indent_not_equal_raises_nanny_nag_s7_3():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _tok(tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 9), (2, 10), '    x = 1\n'), _tok(tokenize.NAME, 'y', (3, 2), (3, 3), '  y = 2\n')]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(iter(tokens))
    nag = excinfo.value
    assert nag.get_lineno() == 3
    assert nag.get_msg().startswith('indent not equal e.g. ')
    assert nag.get_line() == '  y = 2\n'
