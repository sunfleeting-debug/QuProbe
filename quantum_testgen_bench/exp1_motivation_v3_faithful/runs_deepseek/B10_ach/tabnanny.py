# === Segment 0 ===
import io
import os
import sys
import tokenize
import pytest
import tabnanny
from tabnanny import NannyNag, Whitespace, check, format_witnesses, process_tokens

def tokens_from_source(source):
    """Return a list of tokens for the given source string."""
    return list(tokenize.generate_tokens(io.StringIO(source).readline))

def process_source(source):
    """Run process_tokens over the given source string."""
    process_tokens(tokenize.generate_tokens(io.StringIO(source).readline))

def test_nanny_nag_is_exception_s0_1_s0_1_s0_1_s0_1():
    assert issubclass(NannyNag, Exception)

def test_nanny_nag_stores_attributes_s0_2_s0_2_s0_2_s0_2():
    nag = NannyNag(42, 'some message', '    line text')
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'some message'
    assert nag.get_line() == '    line text'

def test_nanny_nag_can_be_raised_and_caught_s0_3_s0_3_s0_3_s0_3():
    with pytest.raises(NannyNag) as excinfo:
        raise NannyNag(7, 'msg', 'line')
    assert excinfo.value.get_lineno() == 7
    assert excinfo.value.get_msg() == 'msg'
    assert excinfo.value.get_line() == 'line'

def test_whitespace_empty_s0_4_s0_4_s0_4_s0_4():
    ws = Whitespace('')
    assert ws.raw == ''
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.is_simple is True

def test_whitespace_spaces_only_s0_5_s0_5_s0_5_s0_5():
    ws = Whitespace('    ')
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 4

def test_whitespace_tabs_only_s0_6_s0_6_s0_6_s0_6():
    ws = Whitespace('\t\t')
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.is_simple is True

def test_whitespace_mixed_s0_7_s0_7_s0_7_s0_7():
    ws = Whitespace('  \t ')
    assert ws.n == 4
    assert ws.nt == 1
    assert ws.is_simple is False

def test_whitespace_equal_same_s0_8_s0_8_s0_8_s0_8():
    a = Whitespace('    ')
    b = Whitespace('    ')
    assert a.equal(b) is True

def test_whitespace_equal_different_s0_9_s0_9_s0_9_s0_9():
    a = Whitespace('    ')
    b = Whitespace('\t')
    assert a.equal(b) is False

def test_whitespace_indent_level_spaces_s0_10_s0_10_s0_10_s0_10():
    ws = Whitespace('    ')
    assert ws.indent_level(4) == 4
    assert ws.indent_level(8) == 4

def test_whitespace_indent_level_tabs_s0_11_s0_11_s0_11_s0_11():
    ws = Whitespace('\t')
    assert ws.indent_level(4) == 4
    assert ws.indent_level(8) == 8

def test_whitespace_less_simple_s0_12_s0_12_s0_12_s0_12():
    small = Whitespace('  ')
    big = Whitespace('    ')
    assert small.less(big) is True
    assert big.less(small) is False

def test_whitespace_less_equal_returns_false_s0_13_s0_13_s0_13_s0_13():
    a = Whitespace('    ')
    b = Whitespace('    ')
    assert a.less(b) is False

def test_whitespace_not_equal_witness_returns_list_s0_14_s0_14_s0_14_s0_14():
    a = Whitespace('    ')
    b = Whitespace('\t')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for entry in witness:
        assert len(entry) == 3

def test_whitespace_not_less_witness_returns_list_s0_15_s0_15_s0_15_s0_15():
    a = Whitespace('    ')
    b = Whitespace('  ')
    witness = a.not_less_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0

def test_format_witnesses_single_s0_16_s0_16_s0_16_s0_16():
    result = format_witnesses([(4, 4, 8)])
    assert result == 'at tab size 4'

def test_format_witnesses_multiple_s0_17_s0_17_s0_17_s0_17():
    result = format_witnesses([(4, 4, 8), (8, 8, 16)])
    assert result == 'at tab sizes 4, 8'

def test_process_tokens_clean_source_s0_18_s0_18_s0_18_s0_18():
    source = 'def f():\n    return 1\n'
    process_source(source)

def test_process_tokens_empty_source_s0_19_s0_19_s0_19_s0_19():
    process_source('')

def test_process_tokens_comment_only_s0_20_s0_20_s0_20_s0_20():
    process_source('# just a comment\n')

def test_process_tokens_raises_nanny_nag_on_bad_indent_s0_21_s0_21_s0_21_s0_21():
    source = 'if True:\n    x = 1\n\ty = 2\n'
    with pytest.raises(NannyNag):
        process_source(source)

def test_process_tokens_nanny_nag_has_line_info_s0_22_s0_22_s0_22_s0_22():
    source = 'if True:\n    x = 1\n\ty = 2\n'
    with pytest.raises(NannyNag) as excinfo:
        process_source(source)
    nag = excinfo.value
    assert isinstance(nag.get_lineno(), int)
    assert isinstance(nag.get_msg(), str)
    assert isinstance(nag.get_line(), str)

def test_process_tokens_consistent_tabs_ok_s0_23_s0_23_s0_23_s0_23():
    source = 'if True:\n\tx = 1\n\ty = 2\n'
    process_source(source)

def test_process_tokens_consistent_spaces_ok_s0_24_s0_24_s0_24_s0_24():
    source = 'if True:\n    x = 1\n    y = 2\n'
    process_source(source)

def test_check_clean_file_s0_25_s0_25_s0_25_s0_25(tmp_path):
    p = tmp_path / 'clean.py'
    p.write_text('def f():\n    return 1\n')
    check(str(p))

def test_check_bad_file_prints_and_returns_s0_26_s0_26_s0_26_s0_26(tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n\ty = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'bad.py' in out

def test_check_directory_s0_27_s0_27_s0_27_s0_27(tmp_path, capsys):
    (tmp_path / 'a.py').write_text('x = 1\n')
    (tmp_path / 'b.py').write_text('y = 2\n')
    check(str(tmp_path))
    out = capsys.readouterr().out
    assert out == ''

def test_check_directory_with_bad_file_s0_28_s0_28_s0_28_s0_28(tmp_path, capsys):
    (tmp_path / 'good.py').write_text('x = 1\n')
    (tmp_path / 'bad.py').write_text('if True:\n    x = 1\n\ty = 2\n')
    check(str(tmp_path))
    out = capsys.readouterr().out
    assert 'bad.py' in out

def test_check_nonexistent_file_exits_s0_29_s0_29_s0_29_s0_29(capsys):
    with pytest.raises(SystemExit):
        check('/nonexistent/path/does/not/exist.py')

def test_check_verbose_clean_file_s0_30_s0_30_s0_30_s0_30(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'Clean bill of health' in out

def test_check_verbose_bad_file_s0_31_s0_31_s0_31_s0_31(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n\ty = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'trouble in tab city' in out

def test_check_filename_only_s0_32_s0_32_s0_32_s0_32(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n\ty = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'bad.py' in out
    assert '***' not in out

def test_errprint_exits_s0_33_s0_33_s0_33_s0_33(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('some', 'error')
    err = capsys.readouterr().err
    assert 'some error' in err

def test_all_exports_s0_34_s0_34_s0_34_s0_34():
    assert 'check' in tabnanny.__all__
    assert 'NannyNag' in tabnanny.__all__
    assert 'process_tokens' in tabnanny.__all__
import sys
import pytest
import tabnanny

def test_errprint_writes_trailing_newline_s0_35_s1_1_s0_35_s0_35(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('some', 'error')
    err = capsys.readouterr().err
    assert err.endswith('\n')
    assert err == 'some error\n'
import pytest
import tabnanny

def test_process_tokens_nanny_nag_argument_order_s0_35_s1_2_s1_1_s0_36():
    source = 'if True:\n    x = 1\n\ty = 2\n'
    tokens = tabnanny.tokenize.generate_tokens(iter(source.splitlines(True)).__next__)
    with pytest.raises(tabnanny.NannyNag) as excinfo:
        tabnanny.process_tokens(tokens)
    nag = excinfo.value
    msg = nag.get_msg()
    line = nag.get_line()
    assert '\ty = 2' not in msg
    assert '\ty = 2' in line

# === Segment 1 ===
import tabnanny

def test_longest_run_of_spaces_spaces_before_tab_s1_1():
    ws = tabnanny.Whitespace('        \tx = 1\n')
    assert ws.longest_run_of_spaces() == 8

def test_longest_run_of_spaces_multiple_tabs_s1_2():
    ws = tabnanny.Whitespace('    \t\tx = 1\n')
    assert ws.longest_run_of_spaces() == 4
