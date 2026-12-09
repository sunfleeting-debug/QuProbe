# === Segment 0 ===
import tabnanny

def test_whitespace_init_empty_s0_1():
    ws = tabnanny.Whitespace('')
    assert ws.raw == ''
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.norm == ((), 0)
    assert ws.is_simple is True

def test_whitespace_init_only_spaces_s0_2():
    ws = tabnanny.Whitespace('    ')
    assert ws.raw == '    '
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.norm == ((), 4)
    assert ws.is_simple is True

def test_whitespace_init_only_tabs_s0_3():
    ws = tabnanny.Whitespace('\t\t')
    assert ws.raw == '\t\t'
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.norm == ((2,), 0)
    assert ws.is_simple is True

def test_whitespace_init_mixed_spaces_tabs_s0_4():
    ws = tabnanny.Whitespace('  \t \t')
    assert ws.raw == '  \t \t'
    assert ws.n == 5
    assert ws.nt == 2
    assert ws.norm == ((0, 1, 1), 0)
    assert ws.is_simple is False

def test_whitespace_init_break_on_other_char_s0_5():
    ws = tabnanny.Whitespace(' \tx')
    assert ws.raw == ' \tx'
    assert ws.n == 2
    assert ws.nt == 1
    assert ws.norm == ((0, 1), 0)
    assert ws.is_simple is False

def test_whitespace_init_multiple_buckets_s0_6():
    ws = tabnanny.Whitespace(' \t  \t   \t')
    assert ws.raw == ' \t  \t   \t'
    assert ws.n == 9
    assert ws.nt == 3
    assert ws.norm == ((0, 1, 1, 1), 0)
    assert ws.is_simple is False

def test_whitespace_init_trailing_spaces_after_tabs_s0_7():
    ws = tabnanny.Whitespace('\t  ')
    assert ws.raw == '\t  '
    assert ws.n == 3
    assert ws.nt == 1
    assert ws.norm == ((1,), 2)
    assert ws.is_simple is True

def test_whitespace_init_break_after_tabs_s0_8():
    ws = tabnanny.Whitespace('\t\tx')
    assert ws.raw == '\t\tx'
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.norm == ((2,), 0)
    assert ws.is_simple is True

# === Segment 1 ===
import sys
import getopt as real_getopt
import pytest
import tabnanny

def test_main_covers_all_lines_s1_1(monkeypatch):
    calls = {'errprint': [], 'check': []}

    def fake_errprint(*args):
        calls['errprint'].append(args)

    def fake_check(arg):
        calls['check'].append(arg)
    monkeypatch.setattr(tabnanny, 'errprint', fake_errprint)
    monkeypatch.setattr(tabnanny, 'check', fake_check)
    monkeypatch.setattr(tabnanny, 'verbose', 0, raising=False)
    monkeypatch.setattr(tabnanny, 'filename_only', 0, raising=False)

    def raising_getopt(args, shortopts):
        raise real_getopt.error('bad option')
    monkeypatch.setattr(real_getopt, 'getopt', raising_getopt)
    monkeypatch.setattr(sys, 'argv', ['prog', '-q', '-v', 'file1', 'dir2'])
    with pytest.raises(UnboundLocalError):
        tabnanny.main()
    assert len(calls['errprint']) == 1
    assert isinstance(calls['errprint'][0][0], real_getopt.error)
    assert str(calls['errprint'][0][0]) == 'bad option'
    calls['errprint'].clear()
    calls['check'].clear()

    def normal_getopt(args, shortopts):
        return ([('-q', ''), ('-v', '')], ['file1', 'dir2'])
    monkeypatch.setattr(real_getopt, 'getopt', normal_getopt)
    monkeypatch.setattr(sys, 'argv', ['prog', '-q', '-v', 'file1', 'dir2'])
    tabnanny.main()
    assert tabnanny.filename_only == 1
    assert tabnanny.verbose == 1
    assert calls['check'] == ['file1', 'dir2']
    assert calls['errprint'] == []
    calls['errprint'].clear()
    calls['check'].clear()

    def empty_args_getopt(args, shortopts):
        return ([], [])
    monkeypatch.setattr(real_getopt, 'getopt', empty_args_getopt)
    monkeypatch.setattr(sys, 'argv', ['prog'])
    tabnanny.main()
    assert calls['errprint'] == [('Usage:', 'prog', '[-v] file_or_directory ...')]
    assert calls['check'] == []
    calls['errprint'].clear()
    calls['check'].clear()
    tabnanny.filename_only = 0
    tabnanny.verbose = 0

    def q_only_getopt(args, shortopts):
        return ([('-q', '')], ['onlyfile'])
    monkeypatch.setattr(real_getopt, 'getopt', q_only_getopt)
    monkeypatch.setattr(sys, 'argv', ['prog', '-q', 'onlyfile'])
    tabnanny.main()
    assert tabnanny.filename_only == 1
    assert tabnanny.verbose == 0
    assert calls['check'] == ['onlyfile']
    assert calls['errprint'] == []
    calls['errprint'].clear()
    calls['check'].clear()
    tabnanny.filename_only = 0
    tabnanny.verbose = 0

    def v_only_getopt(args, shortopts):
        return ([('-v', '')], ['onlyfile'])
    monkeypatch.setattr(real_getopt, 'getopt', v_only_getopt)
    monkeypatch.setattr(sys, 'argv', ['prog', '-v', 'onlyfile'])
    tabnanny.main()
    assert tabnanny.filename_only == 0
    assert tabnanny.verbose == 1
    assert calls['check'] == ['onlyfile']
    assert calls['errprint'] == []
    tabnanny.filename_only = 0
    tabnanny.verbose = 0

# === Segment 2 ===
import sys
import pytest
import tabnanny

def test_errprint_writes_args_and_exits_s2_1(monkeypatch):
    written = []

    class FakeStderr:

        def write(self, s):
            written.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('a', 'b', 3)
    assert excinfo.value.code == 1
    assert written == ['a', ' b', ' 3', '\n']

def test_errprint_single_arg_s2_2(monkeypatch):
    written = []

    class FakeStderr:

        def write(self, s):
            written.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('only')
    assert excinfo.value.code == 1
    assert written == ['only', '\n']

def test_errprint_no_args_s2_3(monkeypatch):
    written = []

    class FakeStderr:

        def write(self, s):
            written.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint()
    assert excinfo.value.code == 1
    assert written == ['\n']

# === Segment 3 ===
import pytest
from tabnanny import Whitespace

def test_not_equal_witness_returns_differences_s3_1():
    ws1 = Whitespace(' \t')
    ws2 = Whitespace('\t ')
    witness = ws1.not_equal_witness(ws2)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for entry in witness:
        assert isinstance(entry, tuple)
        assert len(entry) == 3
        ts, i1, i2 = entry
        assert isinstance(ts, int)
        assert ts >= 1
        assert i1 != i2
        assert i1 == ws1.indent_level(ts)
        assert i2 == ws2.indent_level(ts)
    n = max(ws1.longest_run_of_spaces(), ws2.longest_run_of_spaces()) + 1
    assert all((1 <= entry[0] <= n for entry in witness))

def test_not_equal_witness_empty_when_equal_s3_2():
    ws1 = Whitespace('    ')
    ws2 = Whitespace('    ')
    witness = ws1.not_equal_witness(ws2)
    assert witness == []

def test_not_equal_witness_single_difference_s3_3():
    ws1 = Whitespace(' ')
    ws2 = Whitespace('\t')
    witness = ws1.not_equal_witness(ws2)
    assert witness == [(2, 1, 2)]

def test_not_equal_witness_multiple_differences_s3_4():
    ws1 = Whitespace('  ')
    ws2 = Whitespace('\t')
    witness = ws1.not_equal_witness(ws2)
    assert witness == [(1, 2, 1), (3, 2, 3)]

# === Segment 4 ===
import tabnanny

def test_not_less_witness_covers_all_lines_s4_1():
    ws_self = tabnanny.Whitespace(' \t  ')
    ws_other = tabnanny.Whitespace('    ')
    assert ws_self.longest_run_of_spaces() == 2
    assert ws_other.longest_run_of_spaces() == 4
    result = ws_self.not_less_witness(ws_other)
    expected = []
    for ts in range(1, 6):
        if ws_self.indent_level(ts) >= ws_other.indent_level(ts):
            expected.append((ts, ws_self.indent_level(ts), ws_other.indent_level(ts)))
    assert result == expected
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 3
        assert item[1] >= item[2]
    ws_a = tabnanny.Whitespace('')
    ws_b = tabnanny.Whitespace('\t\t\t')
    assert ws_a.longest_run_of_spaces() == 0
    assert ws_b.longest_run_of_spaces() == 0
    empty_result = ws_a.not_less_witness(ws_b)
    assert empty_result == []

# === Segment 5 ===
import tabnanny

def test_format_witnesses_single_s5_1():
    w = [(8, 0)]
    result = tabnanny.format_witnesses(w)
    assert result == 'at tab size 8'

def test_format_witnesses_multiple_s5_2():
    w = [(8, 0), (4, 1), (2, 2)]
    result = tabnanny.format_witnesses(w)
    assert result == 'at tab sizes 8, 4, 2'

def test_format_witnesses_empty_s5_3():
    w = []
    result = tabnanny.format_witnesses(w)
    assert result == 'at tab size '

# === Segment 6 ===
import pytest
import tabnanny

def test_process_tokens_success_calls_internal_s6_1(monkeypatch):
    calls = []

    def fake_process_tokens(tokens):
        calls.append(tokens)
    monkeypatch.setattr(tabnanny, '_process_tokens', fake_process_tokens)
    tokens = [('token', 'value')]
    result = tabnanny.process_tokens(tokens)
    assert result is None
    assert calls == [tokens]

def test_process_tokens_raises_nanny_nag_on_tab_error_s6_2(monkeypatch):

    def fake_process_tokens(tokens):
        raise TabError('bad indentation', ('file.py', 42, 7, '    x = 1\n'))
    monkeypatch.setattr(tabnanny, '_process_tokens', fake_process_tokens)
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens([])
    nag = excinfo.value
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'bad indentation'
    assert nag.get_line() == '    x = 1\n'

# === Segment 7 ===
import pytest
from tabnanny import Whitespace

def test_equal_returns_true_for_identical_norm_s7_1():
    a = Whitespace('    ')
    b = Whitespace('    ')
    assert a.equal(b) is True

def test_equal_returns_false_for_different_norm_s7_2():
    a = Whitespace('    ')
    b = Whitespace('\t')
    assert a.equal(b) is False

def test_equal_compares_norm_attribute_directly_s7_3():
    a = Whitespace('  \t  ')
    b = Whitespace('  \t  ')
    assert a.norm == b.norm
    assert a.equal(b) is True
    c = Whitespace('  \t ')
    assert a.norm != c.norm
    assert a.equal(c) is False

def test_equal_with_empty_whitespace_s7_4():
    a = Whitespace('')
    b = Whitespace('')
    assert a.equal(b) is True
    c = Whitespace(' ')
    assert a.equal(c) is False
    assert c.equal(a) is False

# === Segment 8 ===
import tokenize
import pytest
import tabnanny

def _tok(type_, string, start, end, line):
    return (type_, string, start, end, line)

def test_process_tokens_clean_indentation_s8_1():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _tok(tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _tok(tokenize.OP, '=', (2, 6), (2, 7), '    x = 1\n'), _tok(tokenize.NUMBER, '1', (2, 8), (2, 9), '    x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 9), (2, 10), '    x = 1\n'), _tok(tokenize.DEDENT, '', (3, 0), (3, 0), ''), _tok(tokenize.NAME, 'y', (3, 0), (3, 1), 'y = 2\n'), _tok(tokenize.OP, '=', (3, 2), (3, 3), 'y = 2\n'), _tok(tokenize.NUMBER, '2', (3, 4), (3, 5), 'y = 2\n'), _tok(tokenize.NEWLINE, '\n', (3, 5), (3, 6), 'y = 2\n'), _tok(tokenize.ENDMARKER, '', (4, 0), (4, 0), '')]
    tabnanny._process_tokens(tokens)

def test_process_tokens_indent_not_greater_raises_s8_2():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _tok(tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 5), (2, 6), '    x = 1\n'), _tok(tokenize.INDENT, '    ', (3, 0), (3, 4), '    y = 2\n')]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny._process_tokens(tokens)
    assert excinfo.value.get_lineno() == 3
    assert 'indent not greater' in excinfo.value.get_msg()

def test_process_tokens_indent_not_equal_raises_s8_3():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.INDENT, '    ', (2, 0), (2, 4), '    x = 1\n'), _tok(tokenize.NAME, 'x', (2, 4), (2, 5), '    x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 5), (2, 6), '    x = 1\n'), _tok(tokenize.DEDENT, '', (3, 0), (3, 0), ''), _tok(tokenize.NAME, 'y', (3, 2), (3, 3), '  y = 2\n')]
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny._process_tokens(tokens)
    assert excinfo.value.get_lineno() == 3
    assert 'indent not equal' in excinfo.value.get_msg()

def test_process_tokens_junk_after_newline_ignored_s8_4():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.COMMENT, '# c', (2, 0), (2, 3), '# c\n'), _tok(tokenize.NL, '\n', (2, 3), (2, 4), '# c\n'), _tok(tokenize.NAME, 'x', (3, 0), (3, 1), 'x = 1\n'), _tok(tokenize.OP, '=', (3, 2), (3, 3), 'x = 1\n'), _tok(tokenize.NUMBER, '1', (3, 4), (3, 5), 'x = 1\n'), _tok(tokenize.NEWLINE, '\n', (3, 5), (3, 6), 'x = 1\n'), _tok(tokenize.ENDMARKER, '', (4, 0), (4, 0), '')]
    tabnanny._process_tokens(tokens)

def test_process_tokens_endmarker_equal_empty_s8_5():
    tokens = [_tok(tokenize.NEWLINE, '\n', (1, 0), (1, 1), '\n'), _tok(tokenize.NAME, 'x', (2, 0), (2, 1), 'x = 1\n'), _tok(tokenize.OP, '=', (2, 2), (2, 3), 'x = 1\n'), _tok(tokenize.NUMBER, '1', (2, 4), (2, 5), 'x = 1\n'), _tok(tokenize.NEWLINE, '\n', (2, 5), (2, 6), 'x = 1\n'), _tok(tokenize.ENDMARKER, '', (3, 0), (3, 0), '')]
    tabnanny._process_tokens(tokens)
