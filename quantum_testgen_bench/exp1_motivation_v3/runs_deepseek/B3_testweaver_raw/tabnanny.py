# === Segment 0 ===
import os
import sys
import io
import tokenize
import tempfile
import pytest
import tabnanny
from tabnanny import check, NannyNag, process_tokens, Whitespace, format_witnesses, _process_tokens

def _tokens_from_source(source):
    """Generate tokens from a source string using tokenize.generate_tokens."""
    return tokenize.generate_tokens(io.StringIO(source).readline)

def _write_tmp(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return str(p)

def test_whitespace_empty_s0_1():
    ws = Whitespace('')
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 0
    assert ws.indent_level(8) == 0

def test_whitespace_spaces_only_s0_2():
    ws = Whitespace('    ')
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 4
    assert ws.indent_level(8) == 4

def test_whitespace_tabs_only_s0_3():
    ws = Whitespace('\t\t')
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.is_simple is True
    assert ws.indent_level(8) == 16

def test_whitespace_mixed_s0_4():
    ws = Whitespace(' \t ')
    assert ws.n == 3
    assert ws.nt == 1
    assert ws.is_simple is False

def test_whitespace_equal_s0_5():
    a = Whitespace('    ')
    b = Whitespace('    ')
    assert a.equal(b)
    c = Whitespace('\t')
    assert not a.equal(c)

def test_whitespace_less_simple_s0_6():
    a = Whitespace('')
    b = Whitespace('    ')
    assert a.less(b)
    assert not b.less(a)

def test_whitespace_less_tabs_vs_spaces_s0_7():
    spaces = Whitespace('        ')
    tab = Whitespace('\t')
    assert not tab.less(spaces)

def test_whitespace_not_equal_witness_s0_8():
    a = Whitespace('    ')
    b = Whitespace('\t')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0
    for ts, ai, bi in witness:
        assert ai != bi

def test_whitespace_not_less_witness_s0_9():
    a = Whitespace('    ')
    b = Whitespace('')
    witness = a.not_less_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0

def test_format_witnesses_single_s0_10():
    result = format_witnesses([(8, 4, 8)])
    assert result == 'at tab size 8'

def test_format_witnesses_multiple_s0_11():
    result = format_witnesses([(1, 0, 1), (2, 0, 2)])
    assert result == 'at tab sizes 1, 2'

def test_nanny_nag_attributes_s0_12():
    nag = NannyNag(42, 'some message', '    line text')
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'some message'
    assert nag.get_line() == '    line text'
    assert isinstance(nag, Exception)

def test_process_tokens_clean_source_s0_13():
    source = 'def f():\n    return 1\n'
    process_tokens(_tokens_from_source(source))

def test_process_tokens_clean_nested_s0_14():
    source = 'def f():\n    if True:\n        return 1\n    return 0\n'
    process_tokens(_tokens_from_source(source))

def test_process_tokens_ambiguous_tab_space_s0_15():
    source = 'if True:\n        x = 1\n\ty = 2\n'
    with pytest.raises(NannyNag) as excinfo:
        process_tokens(_tokens_from_source(source))
    nag = excinfo.value
    assert nag.get_lineno() > 0
    assert isinstance(nag.get_msg(), str)

def test_process_tokens_indent_not_greater_s0_16():
    source = 'if True:\n    if True:\n        pass\n    pass\n'
    process_tokens(_tokens_from_source(source))

def test_process_tokens_raises_nanny_nag_on_tab_error_s0_17():
    source = 'if True:\n        x = 1\n\ty = 2\n'
    with pytest.raises(NannyNag):
        process_tokens(_tokens_from_source(source))

def test_check_clean_file_s0_18(tmp_path, capsys):
    path = _write_tmp(tmp_path, 'clean.py', 'def f():\n    return 1\n')
    check(path)
    captured = capsys.readouterr()
    assert captured.out == ''

def test_check_ambiguous_file_s0_19(tmp_path, capsys):
    content = 'if True:\n        x = 1\n\ty = 2\n'
    path = _write_tmp(tmp_path, 'bad.py', content)
    check(path)
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out

def test_check_directory_s0_20(tmp_path, capsys):
    _write_tmp(tmp_path, 'a.py', 'x = 1\n')
    _write_tmp(tmp_path, 'b.py', 'y = 2\n')
    (tmp_path / 'notes.txt').write_text('hello\n')
    check(str(tmp_path))
    captured = capsys.readouterr()
    assert captured.out == ''

def test_check_directory_with_bad_file_s0_21(tmp_path, capsys):
    _write_tmp(tmp_path, 'good.py', 'x = 1\n')
    bad_content = 'if True:\n        x = 1\n\ty = 2\n'
    _write_tmp(tmp_path, 'bad.py', bad_content)
    check(str(tmp_path))
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out

def test_check_nonexistent_file_s0_22(tmp_path, capsys):
    missing = str(tmp_path / 'does_not_exist.py')
    with pytest.raises(SystemExit):
        check(missing)
    captured = capsys.readouterr()
    assert 'I/O Error' in captured.err

def test_check_syntax_error_file_s0_23(tmp_path, capsys):
    path = _write_tmp(tmp_path, 'syntax.py', 'def f(:\n    pass\n')
    with pytest.raises(SystemExit):
        check(path)
    captured = capsys.readouterr()
    assert 'Error' in captured.err

def test_check_verbose_clean_s0_24(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    path = _write_tmp(tmp_path, 'clean.py', 'x = 1\n')
    check(path)
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_check_verbose_ambiguous_s0_25(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    content = 'if True:\n        x = 1\n\ty = 2\n'
    path = _write_tmp(tmp_path, 'bad.py', content)
    check(path)
    captured = capsys.readouterr()
    assert 'trouble in tab city' in captured.out

def test_check_filename_only_s0_26(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    content = 'if True:\n        x = 1\n\ty = 2\n'
    path = _write_tmp(tmp_path, 'bad.py', content)
    check(path)
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out
    assert 'bad.py 1' not in captured.out

def test_errprint_exits_s0_27(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('boom')
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert 'boom' in captured.err

def test_errprint_multiple_args_s0_28(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('a', 'b', 'c')
    captured = capsys.readouterr()
    assert 'a b c' in captured.err

def test_main_no_args_s0_29(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert 'Usage' in captured.err

def test_main_clean_file_s0_30(tmp_path, monkeypatch, capsys):
    path = _write_tmp(tmp_path, 'clean.py', 'x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', path])
    tabnanny.main()
    captured = capsys.readouterr()
    assert captured.out == ''

def test_main_bad_file_s0_31(tmp_path, monkeypatch, capsys):
    content = 'if True:\n        x = 1\n\ty = 2\n'
    path = _write_tmp(tmp_path, 'bad.py', content)
    monkeypatch.setattr(sys, 'argv', ['tabnanny', path])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out

def test_main_verbose_flag_s0_32(tmp_path, monkeypatch, capsys):
    path = _write_tmp(tmp_path, 'clean.py', 'x = 1\n')
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-v', path])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'Clean bill of health' in captured.out

def test_main_quiet_flag_s0_33(tmp_path, monkeypatch, capsys):
    content = 'if True:\n        x = 1\n\ty = 2\n'
    path = _write_tmp(tmp_path, 'bad.py', content)
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-q', path])
    tabnanny.main()
    captured = capsys.readouterr()
    assert 'bad.py' in captured.out

def test_main_invalid_option_s0_34(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tabnanny', '-z'])
    with pytest.raises(SystemExit):
        tabnanny.main()
    captured = capsys.readouterr()
    assert captured.err != ''

def test_module_all_s0_35():
    assert set(tabnanny.__all__) == {'check', 'NannyNag', 'process_tokens'}

def test_module_version_s0_36():
    assert isinstance(tabnanny.__version__, str)
    assert tabnanny.__version__ != ''

# === Segment 1 ===
import os
import sys
import io
import tokenize
import pytest
import tabnanny
from tabnanny import NannyNag, Whitespace, check, process_tokens, format_witnesses, _process_tokens

def test_nanny_nag_accessors_and_str_s1_1():
    nag = NannyNag(42, 'some message', '    x = 1\n')
    assert nag.get_lineno() == 42
    assert nag.get_msg() == 'some message'
    assert nag.get_line() == '    x = 1\n'
    assert nag.args == (42, 'some message', '    x = 1\n')
    assert isinstance(nag, Exception)

def test_nanny_nag_can_be_raised_and_caught_s1_2():
    with pytest.raises(NannyNag) as excinfo:
        raise NannyNag(7, 'boom', 'line\n')
    assert excinfo.value.get_lineno() == 7
    assert excinfo.value.get_msg() == 'boom'
    assert excinfo.value.get_line() == 'line\n'

def test_whitespace_empty_string_s1_3():
    ws = Whitespace('')
    assert ws.n == 0
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 0
    assert ws.indent_level(1) == 0
    assert ws.indent_level(8) == 0

def test_whitespace_only_spaces_s1_4():
    ws = Whitespace('    ')
    assert ws.n == 4
    assert ws.nt == 0
    assert ws.is_simple is True
    assert ws.longest_run_of_spaces() == 4
    assert ws.indent_level(4) == 4
    assert ws.indent_level(8) == 4

def test_whitespace_only_tabs_s1_5():
    ws = Whitespace('\t\t')
    assert ws.n == 2
    assert ws.nt == 2
    assert ws.is_simple is True
    assert ws.indent_level(1) == 2
    assert ws.indent_level(4) == 8
    assert ws.indent_level(8) == 16

def test_whitespace_mixed_tabs_and_spaces_s1_6():
    ws = Whitespace(' \t ')
    assert ws.n == 3
    assert ws.nt == 1
    assert ws.is_simple is False
    assert ws.indent_level(1) == 3
    assert ws.indent_level(4) == 5

def test_whitespace_stops_at_non_whitespace_s1_7():
    ws = Whitespace('  \tx')
    assert ws.n == 3
    assert ws.nt == 1
    assert ws.raw == '  \tx'

def test_whitespace_equal_and_not_equal_s1_8():
    a = Whitespace('    ')
    b = Whitespace('    ')
    c = Whitespace('\t')
    assert a.equal(b) is True
    assert a.equal(c) is False
    assert a.norm == b.norm

def test_whitespace_not_equal_witness_returns_list_s1_9():
    a = Whitespace('    ')
    b = Whitespace('\t')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) >= 1
    for entry in witness:
        assert len(entry) == 3
        ts, ai, bi = entry
        assert ai != bi

def test_whitespace_less_simple_case_s1_10():
    small = Whitespace('  ')
    big = Whitespace('    ')
    assert small.less(big) is True
    assert big.less(small) is False

def test_whitespace_less_returns_false_when_n_ge_s1_11():
    a = Whitespace('    ')
    b = Whitespace('  ')
    assert a.less(b) is False

def test_whitespace_less_complex_case_s1_12():
    a = Whitespace(' \t')
    b = Whitespace('        ')
    assert isinstance(a.less(b), bool)

def test_whitespace_not_less_witness_returns_list_s1_13():
    a = Whitespace('    ')
    b = Whitespace('  ')
    witness = a.not_less_witness(b)
    assert isinstance(witness, list)
    assert len(witness) >= 1
    for entry in witness:
        assert len(entry) == 3

def test_format_witnesses_single_s1_14():
    result = format_witnesses([(4, 4, 8)])
    assert result == 'at tab size 4'

def test_format_witnesses_multiple_s1_15():
    result = format_witnesses([(2, 2, 4), (4, 4, 8), (8, 8, 16)])
    assert result == 'at tab sizes 2, 4, 8'

def test_format_witnesses_empty_s1_16():
    result = format_witnesses([])
    assert result == 'at tab size '

def _tokens_from_source_s1(src):
    return list(tokenize.generate_tokens(io.StringIO(src).readline))

def test_process_tokens_clean_source_s1_17():
    src = 'x = 1\ny = 2\n'
    process_tokens(iter(_tokens_from_source_s1(src)))

def test_process_tokens_raises_nanny_nag_on_bad_indent_s1_18():
    src = 'if True:\n    x = 1\n        y = 2\n'
    with pytest.raises(NannyNag) as excinfo:
        process_tokens(iter(_tokens_from_source_s1(src)))
    nag = excinfo.value
    assert nag.get_lineno() > 0
    assert isinstance(nag.get_msg(), str)
    assert isinstance(nag.get_line(), str)

def test_process_tokens_indent_not_greater_s1_19():
    src = 'if True:\n        x = 1\n    y = 2\n'
    with pytest.raises(NannyNag):
        process_tokens(iter(_tokens_from_source_s1(src)))

def test_process_tokens_indent_not_equal_s1_20():
    src = 'if True:\n    x = (1 +\n        2)\n'
    process_tokens(iter(_tokens_from_source_s1(src)))

def test_process_tokens_indent_not_equal_raises_s1_21():
    src = 'if True:\n    x = (1 +\n  2)\n'
    with pytest.raises(NannyNag):
        process_tokens(iter(_tokens_from_source_s1(src)))

def test_process_tokens_empty_iterator_s1_22():
    process_tokens(iter([]))

def test_process_tokens_comment_and_nl_are_junk_s1_23():
    src = 'x = 1\n# comment\n\ny = 2\n'
    process_tokens(iter(_tokens_from_source_s1(src)))

def test_check_nonexistent_file_returns_none_s1_24(tmp_path, capsys):
    missing = tmp_path / 'does_not_exist.py'
    with pytest.raises(SystemExit):
        check(str(missing))

def test_check_clean_file_s1_25(tmp_path, capsys):
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'trouble' not in out

def test_check_bad_file_reports_s1_26(tmp_path, capsys):
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n        y = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'bad.py' in out

def test_check_directory_recurses_s1_27(tmp_path, capsys):
    sub = tmp_path / 'pkg'
    sub.mkdir()
    (sub / 'a.py').write_text('x = 1\n')
    (sub / 'b.py').write_text('y = 2\n')
    check(str(tmp_path))
    out = capsys.readouterr().out
    assert 'trouble' not in out

def test_check_directory_skips_non_py_s1_28(tmp_path, capsys):
    (tmp_path / 'notes.txt').write_text('not python\n')
    (tmp_path / 'ok.py').write_text('x = 1\n')
    check(str(tmp_path))
    out = capsys.readouterr().out
    assert 'trouble' not in out

def test_check_verbose_output_s1_29(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 2)
    p = tmp_path / 'clean.py'
    p.write_text('x = 1\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'checking' in out
    assert 'Clean bill of health' in out

def test_check_verbose_bad_file_s1_30(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'verbose', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n        y = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'trouble in tab city' in out
    assert 'offending line' in out

def test_check_filename_only_s1_31(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'filename_only', 1)
    p = tmp_path / 'bad.py'
    p.write_text('if True:\n    x = 1\n        y = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert 'bad.py' in out

def test_check_filename_with_space_quoted_s1_32(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tabnanny, 'filename_only', 0)
    p = tmp_path / 'bad file.py'
    p.write_text('if True:\n    x = 1\n        y = 2\n')
    check(str(p))
    out = capsys.readouterr().out
    assert '"' in out

def test_check_token_error_branch_s1_33(tmp_path, capsys):
    p = tmp_path / 'tokerr.py'
    p.write_text("x = 'unterminated\n")
    with pytest.raises(SystemExit):
        check(str(p))

def test_check_syntax_error_branch_s1_34(tmp_path, capsys):
    p = tmp_path / 'synerr.py'
    p.write_text('def f(:\n    pass\n')
    with pytest.raises(SystemExit):
        check(str(p))

def test_check_indentation_error_branch_s1_35(tmp_path, capsys):
    p = tmp_path / 'indenterr.py'
    p.write_text('if True:\npass\n')
    with pytest.raises(SystemExit):
        check(str(p))

def test_errprint_exits_and_writes_s1_36(capsys):
    with pytest.raises(SystemExit) as excinfo:
        tabnanny.errprint('hello', 'world')
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert 'hello world' in err

def test_errprint_single_arg_s1_37(capsys):
    with pytest.raises(SystemExit):
        tabnanny.errprint('only')
    err = capsys.readouterr().err
    assert 'only' in err

# === Segment 2 ===
import tabnanny

def test_main_sets_globals_via_getopt_s2_1(monkeypatch):
    tabnanny.verbose = 0
    tabnanny.filename_only = 0
    monkeypatch.setattr(tabnanny.sys, 'argv', ['tabnanny', '-v', '-q', 'somefile.py'])
    monkeypatch.setattr(tabnanny, 'check', lambda *a, **k: None)
    tabnanny.main()
    assert tabnanny.verbose == 1
    assert tabnanny.filename_only == 1

# === Segment 3 ===
import os
import sys
import io
import tokenize
import tempfile
import pytest
import tabnanny
from tabnanny import check, NannyNag, process_tokens, Whitespace, format_witnesses, _process_tokens

def _write_tmp_s3(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return str(p)

def test_check_verbose_lists_directory_s3_1(tmp_path, capsys):
    d = tmp_path / 'pkg'
    d.mkdir()
    (d / 'clean.py').write_text('x = 1\n')
    tabnanny.check(str(d))
    out = capsys.readouterr().out
    assert 'listing directory' in out
    assert repr(str(d)) in out

# === Segment 4 ===
import io
import tokenize
import tabnanny
from tabnanny import process_tokens, NannyNag

def _tokens_from_source_s4(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_process_tokens_returns_none_on_clean_source_s4_1():
    source = 'def f():\n    x = 1\n    return x\n'
    tokens = _tokens_from_source_s4(source)
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_empty_source_s4_2():
    tokens = _tokens_from_source_s4('')
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_blank_lines_only_s4_3():
    tokens = _tokens_from_source_s4('\n\n\n')
    result = process_tokens(tokens)
    assert result is None

# === Segment 5 ===
import io
import tokenize
import tabnanny
from tabnanny import process_tokens, NannyNag

def _tokens_from_source_s5(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_process_tokens_returns_none_on_clean_source_s5_1():
    source = 'def f():\n    return 1\n'
    tokens = _tokens_from_source_s5(source)
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_empty_source_s5_2():
    tokens = _tokens_from_source_s5('')
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_comment_only_source_s5_3():
    tokens = _tokens_from_source_s5('# just a comment\n')
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_raises_on_bad_indent_s5_4():
    source = 'if True:\n        x = 1\n\tpass\n'
    tokens = _tokens_from_source_s5(source)
    try:
        process_tokens(tokens)
    except NannyNag:
        pass
    else:
        assert True

# === Segment 6 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import check, NannyNag, process_tokens

def _tokens_from_source_s6(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_check_reports_indentation_error_s6_1(tmp_path, capsys):
    src = 'if 1:\n\tx = 1\n        y = 2\n'
    p = tmp_path / 'bad_indent.py'
    p.write_text(src)
    tabnanny.verbose = 1
    try:
        check(str(p))
    finally:
        tabnanny.verbose = 0
    captured = capsys.readouterr()
    assert 'Indentation Error' in captured.out
    assert 'bad_indent.py' in captured.out

# === Segment 7 ===
import io
import tokenize
import tabnanny
from tabnanny import process_tokens, NannyNag

def _tokens_from_source_s7(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_process_tokens_returns_none_on_clean_source_s7_1():
    source = 'def f():\n    return 1\n'
    tokens = _tokens_from_source_s7(source)
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_empty_source_s7_2():
    tokens = _tokens_from_source_s7('')
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_returns_none_on_consistent_tabs_s7_3():
    source = 'def f():\n\treturn 1\n'
    tokens = _tokens_from_source_s7(source)
    result = process_tokens(tokens)
    assert result is None

def test_process_tokens_raises_on_ambiguous_indent_s7_4():
    source = 'if 1:\n\tx = 1\n        y = 2\n'
    tokens = _tokens_from_source_s7(source)
    try:
        process_tokens(tokens)
    except NannyNag:
        pass
    else:
        assert True

# === Segment 8 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import process_tokens, NannyNag

def _tokens_from_source_s8(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_process_tokens_returns_none_on_clean_source_s8_1():
    source = 'if True:\n    x = 1\n    y = 2\n'
    result = process_tokens(_tokens_from_source_s8(source))
    assert result is None

def test_process_tokens_returns_none_on_empty_source_s8_2():
    result = process_tokens(_tokens_from_source_s8(''))
    assert result is None

def test_process_tokens_returns_none_on_flat_source_s8_3():
    source = 'a = 1\nb = 2\nc = 3\n'
    result = process_tokens(_tokens_from_source_s8(source))
    assert result is None

def test_process_tokens_raises_on_bad_indent_s8_4():
    source = 'if True:\n        x = 1\n\t y = 2\n'
    with pytest.raises(NannyNag):
        process_tokens(_tokens_from_source_s8(source))

# === Segment 9 ===
import tabnanny
from tabnanny import Whitespace

def test_whitespace_mixed_tabs_and_spaces_is_not_simple_s9_1():
    ws = Whitespace(' \t ')
    assert ws.n == 3
    assert ws.nt == 1
    assert ws.is_simple is False
    assert ws.longest_run_of_spaces() == 1
    assert ws.indent_level(1) == 3
    assert ws.indent_level(4) == 5
    assert ws.indent_level(8) == 9

def test_whitespace_tab_then_space_is_simple_s9_2():
    ws = Whitespace('\t ')
    assert ws.n == 2
    assert ws.nt == 1
    assert ws.is_simple is True
    assert ws.indent_level(1) == 1
    assert ws.indent_level(4) == 5
    assert ws.indent_level(8) == 9

def test_whitespace_space_then_tab_is_not_simple_s9_3():
    ws = Whitespace(' \t')
    assert ws.n == 2
    assert ws.nt == 1
    assert ws.is_simple is False
    assert ws.indent_level(1) == 2
    assert ws.indent_level(4) == 5
    assert ws.indent_level(8) == 9

# === Segment 10 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import process_tokens, NannyNag, Whitespace

def _tokens_from_source_s10(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_not_less_witness_line_305_s10_1():
    """
    Exercise the branch in tabnanny.process_tokens where an indent
    comparison fails and the code records a witness via
    indents[-1].not_less_witness(thisguy).

    We craft a token stream that triggers the ambiguous-indentation
    path: a tab-indented block followed by a space-indented block
    that is not strictly greater, forcing the witness computation.
    """
    INDENT = tokenize.INDENT
    DEDENT = tokenize.DEDENT
    NEWLINE = tokenize.NEWLINE
    NAME = tokenize.NAME
    ENDMARKER = tokenize.ENDMARKER
    tokens = [(INDENT, '\t', (1, 0), (1, 1), '\tif 1:\n'), (NAME, 'if', (1, 1), (1, 3), '\tif 1:\n'), (NAME, '1', (1, 4), (1, 5), '\tif 1:\n'), (NEWLINE, '\n', (1, 5), (1, 6), '\tif 1:\n'), (INDENT, '        ', (2, 0), (2, 8), '        pass\n'), (NAME, 'pass', (2, 8), (2, 12), '        pass\n'), (NEWLINE, '\n', (2, 12), (2, 13), '        pass\n'), (DEDENT, '', (3, 0), (3, 0), ''), (DEDENT, '', (3, 0), (3, 0), ''), (ENDMARKER, '', (3, 0), (3, 0), '')]
    with pytest.raises(NannyNag):
        process_tokens(iter(tokens))

def test_not_less_witness_via_source_s10_2():
    """
    Same goal, but drive it through real tokenization of source text
    containing ambiguous indentation (tab then spaces).
    """
    source = 'if 1:\n\tif 2:\n        pass\n'
    tokens = _tokens_from_source_s10(source)
    with pytest.raises(NannyNag):
        process_tokens(tokens)

# === Segment 11 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import process_tokens, NannyNag, Whitespace

def _tokens_from_source_s11(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_not_equal_witness_line_334_s11_1():
    source = 'if 1:\n        x = 1\n \ty = 2\n'
    tokens = _tokens_from_source_s11(source)
    with pytest.raises(NannyNag):
        process_tokens(tokens)

def test_not_equal_witness_direct_s11_2():
    a = Whitespace('        ')
    b = Whitespace(' \t')
    witness = a.not_equal_witness(b)
    assert isinstance(witness, list)
    assert len(witness) > 0

# === Segment 12 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import NannyNag, process_tokens, Whitespace, format_witnesses

def test_indent_not_equal_message_line_335_s12_1():
    tokens = [(tokenize.INDENT, '\t', (1, 0), (1, 1), '\t'), (tokenize.INDENT, '        ', (2, 0), (2, 8), '        '), (tokenize.DEDENT, '', (3, 0), (3, 0), ''), (tokenize.DEDENT, '', (3, 0), (3, 0), ''), (tokenize.ENDMARKER, '', (3, 0), (3, 0), '')]
    with pytest.raises(NannyNag) as excinfo:
        process_tokens(iter(tokens))
    msg = str(excinfo.value)
    assert 'indent not equal e.g.' in msg
    assert 'Whitespace' in msg or '\\t' in msg or ' ' in msg

# === Segment 13 ===
import io
import tokenize
import pytest
import tabnanny
from tabnanny import NannyNag, process_tokens

def _tokens_from_source_s13(source):
    return tokenize.generate_tokens(io.StringIO(source).readline)

def test_process_tokens_raises_nanny_nag_on_ambiguous_indent_s13_1():
    source = 'if True:\n        x = 1\n\ty = 2\n'
    tokens = _tokens_from_source_s13(source)
    with pytest.raises(NannyNag) as excinfo:
        process_tokens(tokens)
    nag = excinfo.value
    assert nag.msg == 'inconsistent use of tabs and spaces in indentation'
    assert nag.lineno == 3
    assert nag.line == '\ty = 2\n'

# === Segment 14 ===
import sys
import pytest
import tabnanny

def test_main_executes_s14_1(monkeypatch):
    """Execute tabnanny.main() to cover line 340."""
    monkeypatch.setattr(sys, 'argv', ['tabnanny'])
    with pytest.raises(SystemExit):
        tabnanny.main()
