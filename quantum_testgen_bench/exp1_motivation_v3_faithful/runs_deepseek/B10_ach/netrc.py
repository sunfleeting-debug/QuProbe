# === Segment 0 ===
import os
import stat
import sys
import pytest
from netrc import netrc, NetrcParseError

def write_netrc(tmp_path, content, name='.netrc'):
    p = tmp_path / name
    p.write_text(content, encoding='utf-8')
    return str(p)

def test_netrc_parse_simple_machine_s0_1_s0_1_s0_1_s0_1(tmp_path):
    path = write_netrc(tmp_path, 'machine example.com login alice password secret\n')
    n = netrc(path)
    assert n.authenticators('example.com') == ('alice', '', 'secret')

def test_netrc_parse_with_account_s0_2_s0_2_s0_2_s0_2(tmp_path):
    path = write_netrc(tmp_path, 'machine example.com login alice account acct password secret\n')
    n = netrc(path)
    assert n.authenticators('example.com') == ('alice', 'acct', 'secret')

def test_netrc_parse_user_alias_for_login_s0_3_s0_3_s0_3_s0_3(tmp_path):
    path = write_netrc(tmp_path, 'machine example.com user bob password pw\n')
    n = netrc(path)
    assert n.authenticators('example.com') == ('bob', '', 'pw')

def test_netrc_parse_multiple_machines_s0_4_s0_4_s0_4_s0_4(tmp_path):
    content = 'machine a.example login ua password pa\nmachine b.example login ub password pb\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('a.example') == ('ua', '', 'pa')
    assert n.authenticators('b.example') == ('ub', '', 'pb')

def test_netrc_default_entry_s0_5_s0_5_s0_5_s0_5(tmp_path):
    content = 'machine a.example login ua password pa\ndefault login du password dp\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('a.example') == ('ua', '', 'pa')
    assert n.authenticators('unknown.example') == ('du', '', 'dp')

def test_netrc_authenticators_missing_returns_none_s0_6_s0_6_s0_6_s0_6(tmp_path):
    path = write_netrc(tmp_path, 'machine a.example login ua password pa\n')
    n = netrc(path)
    assert n.authenticators('nope.example') is None

def test_netrc_comments_ignored_s0_7_s0_7_s0_7_s0_7(tmp_path):
    content = '# a comment line\nmachine a.example login ua password pa # trailing comment\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('a.example') == ('ua', '', 'pa')

def test_netrc_quoted_tokens_s0_8_s0_8_s0_8_s0_8(tmp_path):
    content = 'machine "a.example" login "user name" password "p w"\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('a.example') == ('user name', '', 'p w')

def test_netrc_escaped_characters_s0_9_s0_9_s0_9_s0_9(tmp_path):
    content = 'machine a.example login us\\er password pa\\ss\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('a.example') == ('user', '', 'pass')

def test_netrc_macdef_s0_10_s0_10_s0_10_s0_10(tmp_path):
    content = 'macdef init\ncd /tmp\nls\n\nmachine a.example login ua password pa\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    assert 'init' in n.macros
    assert n.macros['init'] == ['cd /tmp\n', 'ls\n']
    assert n.authenticators('a.example') == ('ua', '', 'pa')

def test_netrc_repr_roundtrip_s0_11_s0_11_s0_11_s0_11(tmp_path):
    content = 'machine a.example login ua account aa password pa\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    rep = repr(n)
    assert 'machine a.example' in rep
    assert 'login ua' in rep
    assert 'account aa' in rep
    assert 'password pa' in rep

def test_netrc_repr_includes_macros_s0_12_s0_12_s0_12_s0_12(tmp_path):
    content = 'macdef init\nfoo\n\n'
    path = write_netrc(tmp_path, content)
    n = netrc(path)
    rep = repr(n)
    assert 'macdef init' in rep
    assert 'foo' in rep

def test_netrc_bad_toplevel_token_s0_13_s0_13_s0_13_s0_13(tmp_path):
    path = write_netrc(tmp_path, 'bogus something\n')
    with pytest.raises(NetrcParseError):
        netrc(path)

def test_netrc_bad_follower_token_s0_14_s0_14_s0_14_s0_14(tmp_path):
    path = write_netrc(tmp_path, 'machine a.example bogus value\n')
    with pytest.raises(NetrcParseError):
        netrc(path)

def test_netrc_missing_machine_name_s0_15_s0_15_s0_15_s0_15(tmp_path):
    path = write_netrc(tmp_path, 'machine\n')
    with pytest.raises(NetrcParseError):
        netrc(path)

def test_netrc_macdef_missing_terminator_s0_16_s0_16_s0_16_s0_16(tmp_path):
    path = write_netrc(tmp_path, 'macdef init\nfoo\n')
    with pytest.raises(NetrcParseError):
        netrc(path)

def test_netrc_parse_error_str_s0_17_s0_17_s0_17_s0_17():
    err = NetrcParseError('bad thing', 'somefile', 42)
    s = str(err)
    assert 'bad thing' in s
    assert 'somefile' in s
    assert '42' in s

def test_netrc_empty_file_s0_18_s0_18_s0_18_s0_18(tmp_path):
    path = write_netrc(tmp_path, '')
    n = netrc(path)
    assert n.hosts == {}
    assert n.macros == {}
    assert n.authenticators('anything') is None

def test_netrc_default_file_path_s0_19_s0_19_s0_19_s0_19(monkeypatch, tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    netrc_file = home / '.netrc'
    netrc_file.write_text('machine a.example login ua password pa\n', encoding='utf-8')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(home) if p == '~' else p)
    n = netrc()
    assert n.authenticators('a.example') == ('ua', '', 'pa')

def test_netrc_security_check_skipped_for_explicit_file_s0_20_s0_20_s0_20_s0_20(tmp_path):
    path = write_netrc(tmp_path, 'machine a.example login ua password pa\n')
    os.chmod(path, 438)
    n = netrc(path)
    assert n.authenticators('a.example') == ('ua', '', 'pa')

def test_netrc_anonymous_login_skips_security_check_s0_21_s0_21_s0_21_s0_21(monkeypatch, tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    netrc_file = home / '.netrc'
    netrc_file.write_text('machine a.example login anonymous password pa\n', encoding='utf-8')
    os.chmod(str(netrc_file), 438)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(home) if p == '~' else p)
    n = netrc()
    assert n.authenticators('a.example') == ('anonymous', '', 'pa')
import io
import os
import stat
import sys
import pytest
import netrc as netrc_module
from netrc import netrc, NetrcParseError, _netrclex

def _write(tmp_path, content, name='.netrc'):
    p = tmp_path / name
    p.write_text(content, encoding='utf-8')
    return str(p)

def test_lexer_quoted_token_with_escaped_quote_s1_1_s0_22_s0_22_s0_22():
    lexer = _netrclex(io.StringIO('"a\\"b" rest'))
    assert lexer.get_token() == 'a"b'
    assert lexer.get_token() == 'rest'

def test_lexer_quoted_token_with_backslash_escape_s1_2_s0_23_s0_23_s0_23():
    lexer = _netrclex(io.StringIO('"a\\\\b"'))
    assert lexer.get_token() == 'a\\b'

def test_lexer_unterminated_quote_returns_partial_s1_3_s0_24_s0_24_s0_24():
    lexer = _netrclex(io.StringIO('"unterminated'))
    assert lexer.get_token() == 'unterminated'

def test_lexer_pushback_order_s1_4_s0_25_s0_25_s0_25():
    lexer = _netrclex(io.StringIO(''))
    lexer.push_token('first')
    lexer.push_token('second')
    assert lexer.get_token() == 'first'
    assert lexer.get_token() == 'second'

def test_lexer_lineno_increments_on_newline_s1_5_s0_26_s0_26_s0_26():
    lexer = _netrclex(io.StringIO('a\nb\nc'))
    assert lexer.get_token() == 'a'
    assert lexer.lineno == 2
    assert lexer.get_token() == 'b'
    assert lexer.lineno == 3

def test_lexer_escaped_whitespace_inside_token_s1_6_s0_27_s0_27_s0_27():
    lexer = _netrclex(io.StringIO('foo\\ bar baz'))
    assert lexer.get_token() == 'foo bar'
    assert lexer.get_token() == 'baz'

def test_netrc_parse_error_str_formatting_s1_7_s0_28_s0_28_s0_28():
    err = NetrcParseError('bad thing', '/tmp/x', 42)
    assert err.filename == '/tmp/x'
    assert err.lineno == 42
    assert err.msg == 'bad thing'
    assert str(err) == 'bad thing (/tmp/x, line 42)'

def test_netrc_parse_error_defaults_s1_8_s0_29_s0_29_s0_29():
    err = NetrcParseError('oops')
    assert err.filename is None
    assert err.lineno is None
    assert str(err) == 'oops (None, line None)'

def test_bad_toplevel_token_raises_s1_9_s0_30_s0_30_s0_30(tmp_path):
    path = _write(tmp_path, 'bogus foo\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(path)
    assert 'bad toplevel token' in str(ei.value)

def test_missing_machine_name_raises_s1_10_s0_31_s0_31_s0_31(tmp_path):
    path = _write(tmp_path, 'machine\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(path)
    assert "missing 'machine' name" in str(ei.value)

def test_bad_follower_token_raises_s1_11_s0_32_s0_32_s0_32(tmp_path):
    path = _write(tmp_path, 'machine foo\n  bogus bar\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(path)
    assert 'bad follower token' in str(ei.value)

def test_macdef_missing_terminator_raises_s1_12_s0_33_s0_33_s0_33(tmp_path):
    path = _write(tmp_path, 'macdef mymacro\nline1\nline2\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(path)
    assert 'Macro definition missing null line terminator' in str(ei.value)

def test_macdef_parsed_correctly_s1_13_s0_34_s0_34_s0_34(tmp_path):
    content = 'macdef mymacro\nline1\nline2\n\nmachine foo\nlogin u\npassword p\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.macros['mymacro'] == ['line1\n', 'line2\n']
    assert n.hosts['foo'] == ('u', '', 'p')

def test_macdef_empty_body_s1_14_s0_35_s0_35_s0_35(tmp_path):
    content = 'macdef empty\n\nmachine foo\nlogin u\npassword p\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.macros['empty'] == []

def test_default_entry_s1_15_s0_36_s0_36_s0_36(tmp_path):
    path = _write(tmp_path, 'default\nlogin anon\npassword pw\n')
    n = netrc(path)
    assert n.hosts['default'] == ('anon', '', 'pw')
    assert n.authenticators('anything') == ('anon', '', 'pw')

def test_user_alias_for_login_s1_16_s0_37_s0_37_s0_37(tmp_path):
    path = _write(tmp_path, 'machine h\nuser bob\npassword pw\n')
    n = netrc(path)
    assert n.hosts['h'] == ('bob', '', 'pw')

def test_account_field_s1_17_s0_38_s0_38_s0_38(tmp_path):
    path = _write(tmp_path, 'machine h\nlogin u\naccount acct\npassword pw\n')
    n = netrc(path)
    assert n.hosts['h'] == ('u', 'acct', 'pw')

def test_comment_lines_ignored_s1_18_s0_39_s0_39_s0_39(tmp_path):
    content = '# a comment\nmachine h\n# another\nlogin u\npassword pw\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.hosts['h'] == ('u', '', 'pw')

def test_inline_comment_after_token_s1_19_s0_40_s0_40_s0_40(tmp_path):
    content = 'machine h # trailing\nlogin u\npassword pw\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.hosts['h'] == ('u', '', 'pw')

def test_multiple_machines_s1_20_s0_41_s0_41_s0_41(tmp_path):
    content = 'machine a\nlogin ua\npassword pa\nmachine b\nlogin ub\npassword pb\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.hosts['a'] == ('ua', '', 'pa')
    assert n.hosts['b'] == ('ub', '', 'pb')

def test_quoted_values_with_spaces_s1_21_s0_42_s0_42_s0_42(tmp_path):
    content = 'machine h\nlogin "user name"\npassword "p w d"\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.hosts['h'] == ('user name', '', 'p w d')

def test_empty_file_s1_22_s0_43_s0_43_s0_43(tmp_path):
    path = _write(tmp_path, '')
    n = netrc(path)
    assert n.hosts == {}
    assert n.macros == {}

def test_authenticators_missing_host_returns_none_s1_23_s0_44_s0_44_s0_44(tmp_path):
    path = _write(tmp_path, 'machine h\nlogin u\npassword p\n')
    n = netrc(path)
    assert n.authenticators('nope') is None

def test_authenticators_exact_match_s1_24_s0_45_s0_45_s0_45(tmp_path):
    content = 'machine h\nlogin u\npassword p\ndefault\nlogin d\npassword dp\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    assert n.authenticators('h') == ('u', '', 'p')
    assert n.authenticators('other') == ('d', '', 'dp')

def test_repr_roundtrip_basic_s1_25_s0_46_s0_46_s0_46(tmp_path):
    content = 'machine h\nlogin u\npassword p\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    rep = repr(n)
    assert 'machine h' in rep
    assert 'login u' in rep
    assert 'password p' in rep
    assert 'account' not in rep

def test_repr_includes_account_when_present_s1_26_s0_47_s0_47_s0_47(tmp_path):
    content = 'machine h\nlogin u\naccount a\npassword p\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    rep = repr(n)
    assert 'account a' in rep

def test_repr_includes_macros_s1_27_s0_48_s0_48_s0_48(tmp_path):
    content = 'macdef m\nline1\n\nmachine h\nlogin u\npassword p\n'
    path = _write(tmp_path, content)
    n = netrc(path)
    rep = repr(n)
    assert 'macdef m' in rep
    assert 'line1' in rep

def test_security_check_skipped_for_non_default_s1_28_s0_49_s0_49_s0_49(tmp_path):
    path = _write(tmp_path, 'machine h\nlogin u\npassword p\n')
    os.chmod(path, 438)
    n = netrc(path)
    assert n.hosts['h'] == ('u', '', 'p')

def test_security_check_skipped_for_anonymous_s1_29_s0_50_s0_50_s0_50(tmp_path, monkeypatch):
    path = _write(tmp_path, 'machine h\nlogin anonymous\npassword p\n')
    os.chmod(path, 438)
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    monkeypatch.setattr(os, 'getuid', lambda: os.stat(path).st_uid, raising=False)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(tmp_path))
    n = netrc()
    assert n.hosts['h'] == ('anonymous', '', 'p')

def test_security_check_owner_mismatch_s1_30_s0_51_s0_51_s0_51(tmp_path, monkeypatch):
    path = _write(tmp_path, 'machine h\nlogin u\npassword p\n')
    os.chmod(path, 384)
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    real_uid = os.stat(path).st_uid
    monkeypatch.setattr(os, 'getuid', lambda: real_uid + 1, raising=False)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(tmp_path))
    with pytest.raises(NetrcParseError) as ei:
        netrc()
    assert 'does not match' in str(ei.value)

def test_unicode_decode_error_falls_back_to_locale_s1_31_s0_52_s0_52_s0_52(tmp_path, monkeypatch):
    p = tmp_path / '.netrc'
    p.write_bytes(b'machine h\nlogin u\npassword p\xe9\n')
    real_open = open

    def fake_open(file, *args, **kwargs):
        if kwargs.get('encoding') == 'locale':
            kwargs = dict(kwargs)
            kwargs['encoding'] = 'latin-1'
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr('builtins.open', fake_open)
    n = netrc(str(p))
    assert 'h' in n.hosts
    assert n.hosts['h'][2] == 'pé'

def test_getpwuid_fallback_on_import_error_s1_32_s0_53_s0_53_s0_53(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    monkeypatch.delitem(sys.modules, 'pwd', raising=False)
    assert netrc_module._getpwuid(999) == 'uid 999'
import builtins
import os
import pytest
import netrc as netrc_module
from netrc import netrc

def test_unicode_decode_error_locale_strict_raises_s1_33_s1_1_s0_54_s0_54(tmp_path, monkeypatch):
    p = tmp_path / '.netrc'
    p.write_bytes(b'machine h\nlogin u\npassword p\xff\n')
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if kwargs.get('encoding') == 'locale':
            kwargs = dict(kwargs)
            kwargs['encoding'] = 'ascii'
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)
    with pytest.raises(UnicodeDecodeError):
        netrc(str(p))
import pytest
from netrc import NetrcParseError

def test_netrc_parse_error_args_contains_only_msg_s1_1_s0_55():
    err = NetrcParseError('some message', 'somefile', 42)
    assert err.args == ('some message',)

# === Segment 1 ===
import os
import netrc as netrc_module

def test_can_security_check_requires_both_conditions_s1_1(monkeypatch):
    monkeypatch.setattr(os, 'name', 'nt')
    monkeypatch.setattr(os, 'getuid', lambda: 0, raising=False)
    assert netrc_module._can_security_check() is False

def test_can_security_check_false_when_getuid_missing_on_posix_s1_2(monkeypatch):
    monkeypatch.setattr(os, 'name', 'posix')
    monkeypatch.delattr(os, 'getuid', raising=False)
    assert netrc_module._can_security_check() is False
