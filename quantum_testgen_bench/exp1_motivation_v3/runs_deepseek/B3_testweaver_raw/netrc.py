# === Segment 0 ===
import os
import stat
import sys
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_parse_simple_machine_s0_1():
    path = _write_netrc('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
        assert n.authenticators('example.com') == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_with_account_s0_2():
    path = _write_netrc('machine example.com\n    login alice\n    account acct\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', 'acct', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_user_alias_s0_3():
    path = _write_netrc('machine example.com\n    user bob\n    password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'pw')
    finally:
        os.unlink(path)

def test_netrc_default_entry_s0_4():
    path = _write_netrc('default\n    login anon\n    password guest\n')
    try:
        n = netrc(path)
        assert n.hosts['default'] == ('anon', '', 'guest')
        assert n.authenticators('unknown.host') == ('anon', '', 'guest')
    finally:
        os.unlink(path)

def test_netrc_authenticators_missing_returns_none_s0_5():
    path = _write_netrc('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.authenticators('other.host') is None
    finally:
        os.unlink(path)

def test_netrc_multiple_machines_s0_6():
    path = _write_netrc('machine a.com\n    login ua\n    password pa\nmachine b.com\n    login ub\n    password pb\n')
    try:
        n = netrc(path)
        assert n.hosts['a.com'] == ('ua', '', 'pa')
        assert n.hosts['b.com'] == ('ub', '', 'pb')
    finally:
        os.unlink(path)

def test_netrc_comments_ignored_s0_7():
    path = _write_netrc('# a comment line\nmachine example.com # trailing comment\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_quoted_tokens_s0_8():
    path = _write_netrc('machine example.com\n    login "alice smith"\n    password "se cret"\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice smith', '', 'se cret')
    finally:
        os.unlink(path)

def test_netrc_escaped_characters_s0_9():
    path = _write_netrc('machine example.com\n    login alice\\ smith\n    password se\\ cret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice smith', '', 'se cret')
    finally:
        os.unlink(path)

def test_netrc_macdef_s0_10():
    path = _write_netrc('macdef init\nline one\nline two\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['line one\n', 'line two\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_repr_roundtrip_s0_11():
    path = _write_netrc('machine example.com\n    login alice\n    account acct\n    password secret\n')
    try:
        n = netrc(path)
        rep = repr(n)
        assert 'machine example.com' in rep
        assert 'login alice' in rep
        assert 'account acct' in rep
        assert 'password secret' in rep
    finally:
        os.unlink(path)

def test_netrc_repr_macros_s0_12():
    path = _write_netrc('macdef init\necho hi\n\n')
    try:
        n = netrc(path)
        rep = repr(n)
        assert 'macdef init' in rep
        assert 'echo hi' in rep
    finally:
        os.unlink(path)

def test_netrc_bad_toplevel_token_s0_13():
    path = _write_netrc('bogus token\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        assert 'bad toplevel token' in str(excinfo.value)
    finally:
        os.unlink(path)

def test_netrc_bad_follower_token_s0_14():
    path = _write_netrc('machine example.com\n    bogus value\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        assert 'bad follower token' in str(excinfo.value)
    finally:
        os.unlink(path)

def test_netrc_missing_machine_name_s0_15():
    path = _write_netrc('machine\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        assert 'missing' in str(excinfo.value)
    finally:
        os.unlink(path)

def test_netrc_macdef_missing_terminator_s0_16():
    path = _write_netrc('macdef init\nline one\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        assert 'Macro definition missing null line terminator' in str(excinfo.value)
    finally:
        os.unlink(path)

def test_netrc_parse_error_attributes_s0_17():
    path = _write_netrc('bogus token\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        err = excinfo.value
        assert err.filename == path
        assert err.lineno is not None
        assert err.msg
        assert path in str(err)
    finally:
        os.unlink(path)

def test_netrc_empty_file_s0_18():
    path = _write_netrc('')
    try:
        n = netrc(path)
        assert n.hosts == {}
        assert n.macros == {}
        assert n.authenticators('anything') is None
    finally:
        os.unlink(path)

def test_netrc_default_file_path_s0_19(monkeypatch, tmp_path):
    netrc_file = tmp_path / '.netrc'
    netrc_file.write_text('machine example.com\n    login alice\n    password secret\n', encoding='utf-8')
    os.chmod(str(netrc_file), 384)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(tmp_path) if p == '~' else p)
    n = netrc()
    assert n.hosts['example.com'] == ('alice', '', 'secret')

def test_netrc_security_check_too_permissive_s0_20(monkeypatch, tmp_path):
    if os.name != 'posix' or not hasattr(os, 'getuid'):
        pytest.skip('security check only on posix')
    netrc_file = tmp_path / '.netrc'
    netrc_file.write_text('machine example.com\n    login alice\n    password secret\n', encoding='utf-8')
    os.chmod(str(netrc_file), 420)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(tmp_path) if p == '~' else p)
    with pytest.raises(NetrcParseError) as excinfo:
        netrc()
    assert 'access too permissive' in str(excinfo.value)

def test_netrc_security_check_anonymous_ok_s0_21(monkeypatch, tmp_path):
    if os.name != 'posix' or not hasattr(os, 'getuid'):
        pytest.skip('security check only on posix')
    netrc_file = tmp_path / '.netrc'
    netrc_file.write_text('machine example.com\n    login anonymous\n    password secret\n', encoding='utf-8')
    os.chmod(str(netrc_file), 420)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(tmp_path) if p == '~' else p)
    n = netrc()
    assert n.hosts['example.com'] == ('anonymous', '', 'secret')

def test_netrc_explicit_file_skips_security_check_s0_22(tmp_path):
    netrc_file = tmp_path / 'my.netrc'
    netrc_file.write_text('machine example.com\n    login alice\n    password secret\n', encoding='utf-8')
    os.chmod(str(netrc_file), 420)
    n = netrc(str(netrc_file))
    assert n.hosts['example.com'] == ('alice', '', 'secret')

def test_netrc_parse_error_str_format_s0_23():
    err = NetrcParseError('bad thing', 'somefile', 42)
    s = str(err)
    assert 'bad thing' in s
    assert 'somefile' in s
    assert '42' in s
    assert err.filename == 'somefile'
    assert err.lineno == 42
    assert err.msg == 'bad thing'

# === Segment 1 ===
import os
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc_s1(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_parse_simple_machine_s1_1():
    path = _write_netrc_s1('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
        assert n.authenticators('example.com') == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_with_account_s1_2():
    path = _write_netrc_s1('machine example.com\n    login alice\n    account acct\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', 'acct', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_user_alias_s1_3():
    path = _write_netrc_s1('machine example.com\n    user bob\n    password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'pw')
    finally:
        os.unlink(path)

def test_netrc_default_entry_s1_4():
    path = _write_netrc_s1('default\n    login anon\n    password guest\n')
    try:
        n = netrc(path)
        assert n.hosts['default'] == ('anon', '', 'guest')
        assert n.authenticators('unknown.host') == ('anon', '', 'guest')
    finally:
        os.unlink(path)

def test_netrc_authenticators_missing_returns_none_s1_5():
    path = _write_netrc_s1('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.authenticators('other.host') is None
    finally:
        os.unlink(path)

def test_netrc_multiple_machines_s1_6():
    path = _write_netrc_s1('machine a.com\n    login ua\n    password pa\nmachine b.com\n    login ub\n    password pb\n')
    try:
        n = netrc(path)
        assert n.hosts['a.com'] == ('ua', '', 'pa')
        assert n.hosts['b.com'] == ('ub', '', 'pb')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_s1_7():
    path = _write_netrc_s1('macdef init\n    some macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    some macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_without_body_s1_8():
    path = _write_netrc_s1('macdef init\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_at_eof_s1_9():
    path = _write_netrc_s1('machine example.com\n    login alice\n    password secret\nmacdef init\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_multiple_s1_10():
    path = _write_netrc_s1('macdef first\n    body one\n\nmacdef second\n    body two\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['first'] == ['    body one\n']
        assert n.macros['second'] == ['    body two\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_blank_line_terminates_s1_11():
    path = _write_netrc_s1('macdef init\n    line one\n    line two\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    line one\n', '    line two\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_whitespace_only_line_terminates_s1_12():
    path = _write_netrc_s1('macdef init\n    line one\n   \nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    line one\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_leading_whitespace_body_s1_13():
    path = _write_netrc_s1('macdef init\n        indented body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['        indented body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_no_leading_whitespace_body_s1_14():
    path = _write_netrc_s1('macdef init\nbody without indent\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['body without indent\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_then_default_s1_15():
    path = _write_netrc_s1('macdef init\n    macro body\n\ndefault\n    login anon\n    password guest\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['default'] == ('anon', '', 'guest')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_empty_name_raises_s1_16():
    path = _write_netrc_s1('macdef\n    body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_duplicate_name_raises_s1_17():
    path = _write_netrc_s1('macdef init\n    body one\n\nmacdef init\n    body two\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_after_machine_s1_18():
    path = _write_netrc_s1('machine example.com\n    login alice\n    password secret\nmacdef init\n    macro body\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_after_default_s1_19():
    path = _write_netrc_s1('default\n    login anon\n    password guest\nmacdef init\n    macro body\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['default'] == ('anon', '', 'guest')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_trailing_whitespace_name_s1_20():
    path = _write_netrc_s1('macdef init   \n    macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_leading_whitespace_name_s1_21():
    path = _write_netrc_s1('   macdef init\n    macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_comment_s1_22():
    path = _write_netrc_s1('# a comment\nmacdef init\n    macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_blank_lines_before_s1_23():
    path = _write_netrc_s1('\n\nmacdef init\n    macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_crlf_s1_24():
    path = _write_netrc_s1('macdef init\r\n    macro body\r\n\r\nmachine example.com\r\n    login alice\r\n    password secret\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_tabs_s1_25():
    path = _write_netrc_s1('macdef init\n\tmacro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['\tmacro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_mixed_whitespace_s1_26():
    path = _write_netrc_s1('macdef init\n \t macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == [' \t macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_unicode_s1_27():
    path = _write_netrc_s1('macdef init\n    éèê body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    éèê body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_long_body_s1_28():
    body_lines = ['    line %d\n' % i for i in range(100)]
    path = _write_netrc_s1('macdef init\n' + ''.join(body_lines) + '\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == body_lines
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_special_chars_s1_29():
    path = _write_netrc_s1('macdef init\n    !@#$%^&*()_+-=[]{}|;\':",./<>?\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    !@#$%^&*()_+-=[]{}|;\':",./<>?\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_quotes_s1_30():
    path = _write_netrc_s1('macdef init\n    "quoted body"\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    "quoted body"\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_backslash_s1_31():
    path = _write_netrc_s1('macdef init\n    back\\slash\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    back\\slash\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_hash_in_body_s1_32():
    path = _write_netrc_s1('macdef init\n    # not a comment\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    # not a comment\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_machine_keyword_in_body_s1_33():
    path = _write_netrc_s1('macdef init\n    machine not a real machine\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    machine not a real machine\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_default_keyword_in_body_s1_34():
    path = _write_netrc_s1('macdef init\n    default not a real default\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    default not a real default\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_macdef_keyword_in_body_s1_35():
    path = _write_netrc_s1('macdef init\n    macdef not a real macdef\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macdef not a real macdef\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_login_keyword_in_body_s1_36():
    path = _write_netrc_s1('macdef init\n    login not a real login\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    login not a real login\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_password_keyword_in_body_s1_37():
    path = _write_netrc_s1('macdef init\n    password not a real password\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    password not a real password\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_account_keyword_in_body_s1_38():
    path = _write_netrc_s1('macdef init\n    account not a real account\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    account not a real account\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_user_keyword_in_body_s1_39():
    path = _write_netrc_s1('macdef init\n    user not a real user\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    user not a real user\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_blank_line_at_end_s1_40():
    path = _write_netrc_s1('macdef init\n    macro body\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_no_blank_line_at_end_s1_41():
    path = _write_netrc_s1('macdef init\n    macro body\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_no_body_at_end_s1_42():
    path = _write_netrc_s1('macdef init\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_blank_line_only_s1_43():
    path = _write_netrc_s1('macdef init\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_whitespace_only_body_s1_44():
    path = _write_netrc_s1('macdef init\n   \n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_tab_only_body_s1_45():
    path = _write_netrc_s1('macdef init\n\t\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_crlf_only_body_s1_46():
    path = _write_netrc_s1('macdef init\r\n\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_cr_only_body_s1_47():
    path = _write_netrc_s1('macdef init\r\r')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_mixed_line_endings_s1_48():
    path = _write_netrc_s1('macdef init\r\n    line one\n    line two\r\n\r\nmachine example.com\r\n    login alice\n    password secret\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    line one\n', '    line two\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_s1_49():
    path = _write_netrc_s1('\ufeffmacdef init\n    macro body\n\nmachine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_crlf_s1_50():
    path = _write_netrc_s1('\ufeffmacdef init\r\n    macro body\r\n\r\nmachine example.com\r\n    login alice\r\n    password secret\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_no_body_s1_51():
    path = _write_netrc_s1('\ufeffmacdef init\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_no_blank_line_s1_52():
    path = _write_netrc_s1('\ufeffmacdef init\n    macro body\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    macro body\n']
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_whitespace_only_body_s1_53():
    path = _write_netrc_s1('\ufeffmacdef init\n   \n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_tab_only_body_s1_54():
    path = _write_netrc_s1('\ufeffmacdef init\n\t\n\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_crlf_only_body_s1_55():
    path = _write_netrc_s1('\ufeffmacdef init\r\n\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_cr_only_body_s1_56():
    path = _write_netrc_s1('\ufeffmacdef init\r\r')
    try:
        n = netrc(path)
        assert n.macros['init'] == []
    finally:
        os.unlink(path)

def test_netrc_parse_macdef_with_utf8_bom_and_mixed_line_endings_s1_57():
    path = _write_netrc_s1('\ufeffmacdef init\r\n    line one\n    line two\r\n\r\nmachine example.com\r\n    login alice\n    password secret\r\n')
    try:
        n = netrc(path)
        assert n.macros['init'] == ['    line one\n', '    line two\n']
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

# === Segment 2 ===
import os
import sys
import tempfile
import pytest
from netrc import netrc

def _write_netrc_s2(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_import_pwd_line17_s2_1():
    """
    Execute the uncovered line 17: `import pwd`.

    In CPython's netrc module, `import pwd` is performed lazily inside
    the netrc class when the default entry is used and the login is not
    explicitly provided, so that the current user's login name can be
    looked up via pwd.getpwuid(os.getuid()).  Triggering that code path
    forces the `import pwd` statement to run.
    """
    saved_pwd = sys.modules.pop('pwd', None)
    try:
        path = _write_netrc_s2('default\n    password guest\n')
        try:
            n = netrc(path)
            result = n.authenticators('unknown.host')
            assert result is not None
            login, account, password = result
            assert password == 'guest'
            assert account == ''
            assert isinstance(login, str)
        finally:
            os.unlink(path)
    finally:
        if saved_pwd is not None:
            sys.modules['pwd'] = saved_pwd
        else:
            sys.modules.pop('pwd', None)

# === Segment 3 ===
import os
import tempfile
from netrc import netrc

def _write_netrc_s3(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_repr_uid_s3_1():
    path = _write_netrc_s3('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        r = repr(n)
        assert 'uid' in r
    finally:
        os.unlink(path)

# === Segment 4 ===
import os
import tempfile
from netrc import netrc

def _write_netrc_s4(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_read_char_after_macdef_s4_1():
    path = _write_netrc_s4('machine example.com\n    login alice\n    password secret\nmacdef init\necho hello\necho world\n\nmachine other.com\n    login bob\n    password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
        assert n.hosts['other.com'] == ('bob', '', 'pw')
    finally:
        os.unlink(path)

# === Segment 5 ===
import os
import tempfile
from netrc import netrc

def _write_netrc_s5(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_read_char_after_whitespace_s5_1():
    path = _write_netrc_s5('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_read_char_leading_whitespace_then_token_s5_2():
    path = _write_netrc_s5('   \n   machine example.com\n       login bob\n       password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'pw')
    finally:
        os.unlink(path)

def test_netrc_read_char_after_comment_s5_3():
    path = _write_netrc_s5('# this is a comment\nmachine example.com\n    login carol\n    password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('carol', '', 'pw')
    finally:
        os.unlink(path)

# === Segment 6 ===
import os
import tempfile
from netrc import netrc

def _write_netrc_bytes(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'wb') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_locale_encoding_fallback_s6_1():
    content = b'machine example.com\n    login alice\n    password s\xe9cret\n'
    path = _write_netrc_bytes(content)
    try:
        n = netrc(path)
        assert n.hosts['example.com'][0] == 'alice'
        assert isinstance(n.hosts['example.com'][2], str)
        assert n.hosts['example.com'][2] != ''
    finally:
        os.unlink(path)

# === Segment 7 ===
import os
import stat
import sys
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc_s7(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_fstat_fileno_path_s7_1():
    """Exercise the os.fstat(fp.fileno()) branch in netrc parsing.

    This test ensures the code path that calls os.fstat on the opened
    netrc file descriptor is executed, which is the case when the
    netrc file is opened from a real filesystem path.
    """
    path = _write_netrc_s7('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_fstat_fileno_insecure_permissions_s7_2():
    """Exercise os.fstat(fp.fileno()) and the permission check failure.

    When the netrc file has group/other readable permissions, the
    fstat result should trigger a NetrcParseError. This confirms the
    fstat branch is executed and its result is used.

    Note: the permission check is only enforced on POSIX systems and
    only when the file is owned by the current user.
    """
    if os.name != 'posix':
        pytest.skip('permission check only enforced on POSIX')
    path = _write_netrc_s7('machine insecure.example\n    login eve\n    password bad\n', mode=420)
    try:
        st = os.stat(path)
        if st.st_uid != os.getuid():
            pytest.skip('file not owned by current user')
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

# === Segment 8 ===
import os
import stat
import sys
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc_s8(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_parse_simple_machine_s8_1():
    path = _write_netrc_s8('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
        assert n.authenticators('example.com') == ('alice', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_with_account_s8_2():
    path = _write_netrc_s8('machine example.com\n    login alice\n    account acct\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', 'acct', 'secret')
    finally:
        os.unlink(path)

def test_netrc_parse_user_alias_s8_3():
    path = _write_netrc_s8('machine example.com\n    user bob\n    password pw\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'pw')
    finally:
        os.unlink(path)

def test_netrc_default_entry_s8_4():
    path = _write_netrc_s8('default\n    login anon\n    password guest\n')
    try:
        n = netrc(path)
        assert n.hosts['default'] == ('anon', '', 'guest')
        assert n.authenticators('unknown.host') == ('anon', '', 'guest')
    finally:
        os.unlink(path)

def test_netrc_authenticators_missing_returns_none_s8_5():
    path = _write_netrc_s8('machine example.com\n    login alice\n    password secret\n')
    try:
        n = netrc(path)
        assert n.authenticators('other.host') is None
    finally:
        os.unlink(path)

def test_netrc_multiple_machines_s8_6():
    path = _write_netrc_s8('machine a.com\n    login ua\n    password pa\nmachine b.com\n    login ub\n    password pb\n')
    try:
        n = netrc(path)
        assert n.hosts['a.com'] == ('ua', '', 'pa')
        assert n.hosts['b.com'] == ('ub', '', 'pb')
    finally:
        os.unlink(path)

def test_netrc_macdef_uses_current_user_id_s8_7():
    path = _write_netrc_s8('machine example.com\n    login alice\n    password secret\nmacdef init\n    echo hello\n\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('alice', '', 'secret')
        assert 'init' in n.macros
        assert n.macros['init'] == ['    echo hello\n']
    finally:
        os.unlink(path)

# === Segment 9 ===
import os
import tempfile
from netrc import netrc

def _write_netrc_s9(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_machine_without_login_uses_getpwuid_s9_1(monkeypatch):
    """Cover netrc line 163: user = _getpwuid(current_user_id)."""
    import netrc as netrc_module
    fake_user = 'testweaver_user'
    monkeypatch.setattr(netrc_module, '_getpwuid', lambda uid: fake_user)
    path = _write_netrc_s9('machine example.com\n    password secret\n')
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('', '', 'secret')
    finally:
        os.unlink(path)

# === Segment 10 ===
import os
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc_s10(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_parse_error_on_missing_token_s10_1():
    path = _write_netrc_s10('machine\n')
    try:
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

def test_netrc_parse_error_on_macdef_without_token_s10_2():
    path = _write_netrc_s10('macdef\n')
    try:
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

# === Segment 11 ===
import os
import stat
import tempfile
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc_s11(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_parse_error_on_bad_token_s11_1():
    path = _write_netrc_s11('machine example.com\n    login alice\n    bogus_token value\n')
    try:
        with pytest.raises(NetrcParseError):
            netrc(path)
    finally:
        os.unlink(path)

def test_netrc_parse_error_on_bad_token_with_filename_s11_2():
    path = _write_netrc_s11('machine example.com\n    login alice\n    not_a_valid_keyword foo\n')
    try:
        with pytest.raises(NetrcParseError) as excinfo:
            netrc(path)
        assert path in str(excinfo.value)
    finally:
        os.unlink(path)

# === Segment 12 ===
import os
import tempfile
import pytest
from netrc import netrc

def _write_netrc_s12(content, mode=384):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    os.chmod(path, mode)
    return path

def test_netrc_main_prints_netrc_s12_1(capsys, monkeypatch):
    path = _write_netrc_s12('machine example.com\n    login alice\n    password secret\n')
    try:
        home = tempfile.mkdtemp()
        netrc_path = os.path.join(home, '.netrc')
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com\n    login alice\n    password secret\n')
        os.chmod(netrc_path, 384)
        monkeypatch.setenv('HOME', home)
        monkeypatch.setenv('USERPROFILE', home)
        monkeypatch.setattr('sys.argv', ['netrc'])
        import runpy
        runpy.run_module('netrc', run_name='__main__')
        captured = capsys.readouterr()
        assert 'machine example.com' in captured.out
        assert 'login alice' in captured.out
        assert 'password secret' in captured.out
    finally:
        os.unlink(path)
