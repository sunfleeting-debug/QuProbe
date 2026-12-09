# === Segment 0 ===
import io
import os
import stat
import sys
import types
import pytest
from netrc import netrc, NetrcParseError, _netrclex, _can_security_check, _getpwuid

def write(tmp_path, content, name='.netrc', encoding='utf-8'):
    p = tmp_path / name
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding=encoding)
    return str(p)

def lexer_tokens(text):
    fp = io.StringIO(text)
    lx = _netrclex(fp)
    out = []
    while True:
        t = lx.get_token()
        if t == '':
            break
        out.append(t)
    return (out, lx)

def test_parse_error_str_with_all_fields_s0_1():
    e = NetrcParseError('boom', 'f.netrc', 7)
    assert e.msg == 'boom'
    assert e.filename == 'f.netrc'
    assert e.lineno == 7
    assert str(e) == 'boom (f.netrc, line 7)'
    assert e.args == ('boom',)

def test_parse_error_str_defaults_none_s0_2():
    e = NetrcParseError('oops')
    assert e.filename is None
    assert e.lineno is None
    assert str(e) == 'oops (None, line None)'

def test_parse_error_is_exception_s0_3():
    assert issubclass(NetrcParseError, Exception)

def test_can_security_check_matches_os_s0_4(monkeypatch):
    monkeypatch.setattr(os, 'name', 'posix')
    if hasattr(os, 'getuid'):
        assert _can_security_check() is True
    monkeypatch.setattr(os, 'name', 'nt')
    assert _can_security_check() is False

def test_can_security_check_no_getuid_s0_5(monkeypatch):
    monkeypatch.setattr(os, 'name', 'posix')
    monkeypatch.delattr(os, 'getuid', raising=False)
    assert _can_security_check() is False

def test_getpwuid_import_error_s0_6(monkeypatch):
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd')
        return real_import(name, *args, **kwargs)
    monkeypatch.setitem(sys.modules, 'pwd', None)
    monkeypatch.delitem(sys.modules, 'pwd', raising=False)
    import builtins
    monkeypatch.setattr(builtins, '__import__', fake_import)
    assert _getpwuid(1234) == 'uid 1234'

def test_getpwuid_lookup_error_s0_7(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def getpwuid(uid):
        raise LookupError('nope')
    fake_pwd.getpwuid = getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert _getpwuid(99) == 'uid 99'

def test_getpwuid_success_s0_8(monkeypatch):
    fake_pwd = types.ModuleType('pwd')
    fake_pwd.getpwuid = lambda uid: ('alice', 'x', uid)
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert _getpwuid(5) == 'alice'

def test_lexer_skips_whitespace_and_counts_lines_s0_9():
    fp = io.StringIO('\n\t\r  token')
    lx = _netrclex(fp)
    assert lx.get_token() == 'token'
    assert lx.lineno == 2

def test_lexer_quoted_token_preserves_spaces_s0_10():
    tokens, _ = lexer_tokens('"a b"')
    assert tokens == ['a b']

def test_lexer_quoted_escape_s0_11():
    tokens, _ = lexer_tokens('"a\\"b"')
    assert tokens == ['a"b']

def test_lexer_escape_outside_quotes_s0_12():
    tokens, _ = lexer_tokens('a\\ b')
    assert tokens == ['a b']

def test_lexer_unterminated_quote_returns_accumulated_s0_13():
    tokens, _ = lexer_tokens('"abc')
    assert tokens == ['abc']

def test_lexer_eof_mid_token_s0_14():
    tokens, _ = lexer_tokens('abc')
    assert tokens == ['abc']

def test_lexer_push_token_fifo_s0_15():
    fp = io.StringIO('x')
    lx = _netrclex(fp)
    lx.push_token('first')
    lx.push_token('second')
    assert lx.get_token() == 'first'
    assert lx.get_token() == 'second'
    assert lx.get_token() == 'x'

def test_lexer_newline_inside_token_increments_lineno_s0_16():
    fp = io.StringIO('ab\ncd')
    lx = _netrclex(fp)
    assert lx.get_token() == 'ab'
    assert lx.get_token() == 'cd'
    assert lx.lineno == 2

def test_lexer_escape_at_eof_s0_17():
    tokens, _ = lexer_tokens('a\\')
    assert tokens == ['a']

def test_lexer_empty_input_s0_18():
    tokens, _ = lexer_tokens('')
    assert tokens == []

def test_lexer_only_whitespace_s0_19():
    tokens, lx = lexer_tokens('   \n  \t ')
    assert tokens == []
    assert lx.lineno == 2

def test_empty_file_s0_20(tmp_path):
    p = write(tmp_path, '')
    n = netrc(p)
    assert n.hosts == {}
    assert n.macros == {}

def test_comment_only_s0_21(tmp_path):
    p = write(tmp_path, '# just a comment\n')
    n = netrc(p)
    assert n.hosts == {}
    assert n.macros == {}

def test_simple_machine_s0_22(tmp_path):
    p = write(tmp_path, 'machine example.com\nlogin alice\npassword secret\n')
    n = netrc(p)
    assert n.hosts['example.com'] == ('alice', '', 'secret')

def test_machine_with_account_s0_23(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\naccount a\npassword pw\n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', 'a', 'pw')

def test_user_keyword_sets_login_s0_24(tmp_path):
    p = write(tmp_path, 'machine h\nuser bob\npassword pw\n')
    n = netrc(p)
    assert n.hosts['h'] == ('bob', '', 'pw')

def test_default_entry_s0_25(tmp_path):
    p = write(tmp_path, 'default\nlogin d\npassword dp\n')
    n = netrc(p)
    assert n.hosts['default'] == ('d', '', 'dp')

def test_missing_machine_name_s0_26(tmp_path):
    p = write(tmp_path, 'machine\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert "missing 'machine' name" in str(ei.value)

def test_bad_toplevel_token_s0_27(tmp_path):
    p = write(tmp_path, 'bogus stuff\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert 'bad toplevel token' in str(ei.value)

def test_bad_follower_token_s0_28(tmp_path):
    p = write(tmp_path, 'machine h\nbogus v\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert 'bad follower token' in str(ei.value)

def test_missing_follower_value_becomes_empty_s0_29(tmp_path):
    p = write(tmp_path, 'machine h\nlogin\n')
    n = netrc(p)
    assert n.hosts['h'] == ('', '', '')

def test_duplicate_machine_overwrites_s0_30(tmp_path):
    p = write(tmp_path, 'machine h\nlogin first\npassword p1\nmachine h\nlogin second\npassword p2\n')
    n = netrc(p)
    assert n.hosts['h'] == ('second', '', 'p2')

def test_multiple_machines_s0_31(tmp_path):
    p = write(tmp_path, 'machine a\nlogin ua\npassword pa\nmachine b\nlogin ub\npassword pb\n')
    n = netrc(p)
    assert n.hosts['a'] == ('ua', '', 'pa')
    assert n.hosts['b'] == ('ub', '', 'pb')

def test_comment_inside_entry_s0_32(tmp_path):
    p = write(tmp_path, 'machine h\n# comment\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_comment_after_token_same_line_s0_33(tmp_path):
    p = write(tmp_path, 'machine h # trailing\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_macdef_basic_s0_34(tmp_path):
    p = write(tmp_path, 'macdef init\nline1\nline2\n\n')
    n = netrc(p)
    assert n.macros['init'] == ['line1\n', 'line2\n']

def test_macdef_missing_terminator_s0_35(tmp_path):
    p = write(tmp_path, 'macdef init\nline1\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert 'Macro definition missing null line terminator.' in str(ei.value)

def test_macdef_followed_by_machine_s0_36(tmp_path):
    p = write(tmp_path, 'macdef m\nabc\n\nmachine h\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.macros['m'] == ['abc\n']
    assert n.hosts['h'] == ('u', '', 'p')

def test_file_not_found_s0_37(tmp_path):
    with pytest.raises(FileNotFoundError):
        netrc(str(tmp_path / 'does-not-exist'))

def test_authenticators_exact_host_s0_38(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.authenticators('h') == ('u', '', 'p')

def test_authenticators_default_fallback_s0_39(tmp_path):
    p = write(tmp_path, 'default\nlogin d\npassword dp\n')
    n = netrc(p)
    assert n.authenticators('anything') == ('d', '', 'dp')

def test_authenticators_none_s0_40(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.authenticators('other') is None

def test_authenticators_exact_beats_default_s0_41(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\ndefault\nlogin d\npassword dp\n')
    n = netrc(p)
    assert n.authenticators('h') == ('u', '', 'p')
    assert n.authenticators('x') == ('d', '', 'dp')

def test_repr_format_basic_s0_42(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    n = netrc(p)
    rep = repr(n)
    assert 'machine h\n' in rep
    assert '\tlogin u\n' in rep
    assert '\tpassword p\n' in rep
    assert '\taccount' not in rep

def test_repr_includes_account_s0_43(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\naccount a\npassword p\n')
    n = netrc(p)
    rep = repr(n)
    assert '\taccount a\n' in rep

def test_repr_roundtrip_s0_44(tmp_path):
    src = 'machine h\n\tlogin u\n\taccount a\n\tpassword p\n'
    p = write(tmp_path, src)
    n = netrc(p)
    rep = repr(n)
    p2 = write(tmp_path, rep, name='.netrc2')
    n2 = netrc(p2)
    assert n2.hosts == n.hosts

def test_repr_roundtrip_with_macros_s0_45(tmp_path):
    src = 'machine h\n\tlogin u\n\tpassword p\nmacdef m\nabc\ndef\n\n'
    p = write(tmp_path, src)
    n = netrc(p)
    rep = repr(n)
    p2 = write(tmp_path, rep, name='.netrc2')
    n2 = netrc(p2)
    assert n2.hosts == n.hosts
    assert n2.macros == n.macros

def test_security_check_skipped_for_explicit_file_s0_46(tmp_path, monkeypatch):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    os.chmod(p, 438)
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_security_check_anonymous_skipped_s0_47(tmp_path, monkeypatch):
    p = write(tmp_path, 'machine h\nlogin anonymous\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    os.chmod(p, 384)
    n = netrc()
    assert n.hosts['h'] == ('anonymous', '', 'p')

def test_security_check_too_permissive_s0_48(tmp_path, monkeypatch):
    if not _can_security_check():
        pytest.skip('security check not supported on this platform')
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    os.chmod(p, 420)
    with pytest.raises(NetrcParseError) as ei:
        netrc()
    assert 'access too permissive' in str(ei.value)

def test_security_check_owner_mismatch_s0_49(tmp_path, monkeypatch):
    if not _can_security_check():
        pytest.skip('security check not supported on this platform')
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    os.chmod(p, 384)
    real_fstat = os.fstat

    class FakeStat:

        def __init__(self, real):
            self.st_uid = real.st_uid + 1
            self.st_mode = real.st_mode
    monkeypatch.setattr(os, 'fstat', lambda fd: FakeStat(real_fstat(fd)))
    with pytest.raises(NetrcParseError) as ei:
        netrc()
    assert 'does not match' in str(ei.value)

def test_security_check_ok_s0_50(tmp_path, monkeypatch):
    if not _can_security_check():
        pytest.skip('security check not supported on this platform')
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    os.chmod(p, 384)
    n = netrc()
    assert n.hosts['h'] == ('u', '', 'p')

def test_utf8_encoding_used_s0_51(tmp_path):
    p = write(tmp_path, 'machine h\nlogin usér\npassword p\n', encoding='utf-8')
    n = netrc(p)
    assert n.hosts['h'][0] == 'usér'

def test_encoding_fallback_on_unicode_error_s0_52(tmp_path, monkeypatch):
    raw = 'machine h\nlogin usér\npassword p\n'.encode('latin-1')
    p = write(tmp_path, raw)
    calls = []
    real_open = open

    def tracking_open(*args, **kwargs):
        enc = kwargs.get('encoding')
        calls.append(enc)
        if enc == 'locale':
            kwargs = dict(kwargs)
            kwargs['encoding'] = 'latin-1'
        return real_open(*args, **kwargs)
    import builtins
    monkeypatch.setattr(builtins, 'open', tracking_open)
    n = netrc(p)
    assert 'utf-8' in calls
    assert 'locale' in calls
    assert n.hosts['h'][0] == 'usér'

def test_default_netrc_uses_expanduser_s0_53(tmp_path, monkeypatch):
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    n = netrc()
    assert n.hosts['h'] == ('u', '', 'p')

def test_default_netrc_flag_path_s0_54(tmp_path, monkeypatch):
    if not _can_security_check():
        pytest.skip('security check not supported on this platform')
    p = write(tmp_path, 'machine h\nlogin u\npassword p\n')
    monkeypatch.setattr(os.path, 'expanduser', lambda x: str(tmp_path))
    os.chmod(p, 420)
    with pytest.raises(NetrcParseError):
        netrc()
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_token_with_escaped_space_s0_55(tmp_path):
    p = write(tmp_path, 'machine h\nlogin a\\ b\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'][0] == 'a b'

def test_token_with_quoted_space_s0_56(tmp_path):
    p = write(tmp_path, 'machine h\nlogin "a b"\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'][0] == 'a b'

def test_machine_name_quoted_s0_57(tmp_path):
    p = write(tmp_path, 'machine "my host"\nlogin u\npassword p\n')
    n = netrc(p)
    assert 'my host' in n.hosts

def test_macdef_empty_body_s0_58(tmp_path):
    p = write(tmp_path, 'macdef m\n\n')
    n = netrc(p)
    assert n.macros['m'] == []

def test_macdef_then_default_s0_59(tmp_path):
    p = write(tmp_path, 'macdef m\nx\n\ndefault\nlogin d\npassword dp\n')
    n = netrc(p)
    assert n.macros['m'] == ['x\n']
    assert n.hosts['default'] == ('d', '', 'dp')

def test_multiple_entries_preserve_order_in_repr_s0_60(tmp_path):
    p = write(tmp_path, 'machine a\nlogin ua\npassword pa\nmachine b\nlogin ub\npassword pb\n')
    n = netrc(p)
    rep = repr(n)
    assert rep.index('machine a') < rep.index('machine b')

def test_macros_preserve_order_in_repr_s0_61(tmp_path):
    p = write(tmp_path, 'macdef m1\nx\n\nmacdef m2\ny\n\n')
    n = netrc(p)
    rep = repr(n)
    assert rep.index('macdef m1') < rep.index('macdef m2')

def test_lineno_tracking_in_error_s0_62(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\nbogus v\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert ei.value.lineno == 3
    assert ei.value.filename == p

def test_missing_name_error_has_lineno_s0_63(tmp_path):
    p = write(tmp_path, 'machine\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert ei.value.lineno == 2

def test_empty_password_s0_64(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword \n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', '')

def test_login_after_password_s0_65(tmp_path):
    p = write(tmp_path, 'machine h\npassword p\nlogin u\n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_repeated_login_last_wins_s0_66(tmp_path):
    p = write(tmp_path, 'machine h\nlogin a\nlogin b\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'][0] == 'b'

def test_repeated_password_last_wins_s0_67(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword a\npassword b\n')
    n = netrc(p)
    assert n.hosts['h'][2] == 'b'

def test_repeated_account_last_wins_s0_68(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\naccount a\naccount b\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'][1] == 'b'

def test_hash_inside_token_not_comment_s0_69(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u#x\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'][0] == 'u#x'

def test_comment_with_text_after_machine_s0_70(tmp_path):
    p = write(tmp_path, 'machine h\n# c1\n# c2\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', 'p')

def test_macdef_eof_immediately_s0_71(tmp_path):
    p = write(tmp_path, 'macdef m')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    assert 'Macro definition missing null line terminator.' in str(ei.value)

def test_macdef_at_eof_after_name_s0_72(tmp_path):
    p = write(tmp_path, 'macdef m\n')
    with pytest.raises(NetrcParseError):
        netrc(p)

def test_default_then_machine_s0_73(tmp_path):
    p = write(tmp_path, 'default\nlogin d\npassword dp\nmachine h\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.hosts['default'] == ('d', '', 'dp')
    assert n.hosts['h'] == ('u', '', 'p')

def test_login_missing_at_eof_s0_74(tmp_path):
    p = write(tmp_path, 'machine h\nlogin')
    n = netrc(p)
    assert n.hosts['h'] == ('', '', '')

def test_password_missing_at_eof_s0_75(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\npassword')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', '')

def test_account_missing_at_eof_s0_76(tmp_path):
    p = write(tmp_path, 'machine h\nlogin u\naccount')
    n = netrc(p)
    assert n.hosts['h'] == ('u', '', '')

def test_multiple_macdefs_s0_77(tmp_path):
    p = write(tmp_path, 'macdef a\n1\n\nmacdef b\n2\n\n')
    n = netrc(p)
    assert n.macros == {'a': ['1\n'], 'b': ['2\n']}

def test_macdef_with_machine_after_s0_78(tmp_path):
    p = write(tmp_path, 'macdef m\nx\n\nmachine h\nlogin u\npassword p\n')
    n = netrc(p)
    assert n.macros['m'] == ['x\n']
    assert n.hosts['h'] == ('u', '', 'p')

def test_repr_empty_s0_79():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    assert repr(n) == ''

def test_repr_only_macros_s0_80():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {'m': ['a\n', 'b\n']}
    assert repr(n) == 'macdef m\na\nb\n\n'

def test_authenticators_empty_hosts_s0_81():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    assert n.authenticators('x') is None

def test_lexer_pushback_after_eof_s0_82():
    fp = io.StringIO('a')
    lx = _netrclex(fp)
    assert lx.get_token() == 'a'
    assert lx.get_token() == ''
    lx.push_token('z')
    assert lx.get_token() == 'z'
    assert lx.get_token() == ''

def test_lexer_quoted_with_newline_s0_83():
    fp = io.StringIO('"a\nb"')
    lx = _netrclex(fp)
    assert lx.get_token() == 'a\nb'
    assert lx.lineno == 2

def test_lexer_escape_quote_outside_s0_84():
    tokens, _ = lexer_tokens('a\\"b')
    assert tokens == ['a"b']

def test_lexer_multiple_tokens_s0_85():
    tokens, _ = lexer_tokens('a b c')
    assert tokens == ['a', 'b', 'c']

def test_lexer_quoted_then_unquoted_s0_86():
    tokens, _ = lexer_tokens('"a b" c')
    assert tokens == ['a b', 'c']

def test_lexer_escape_backslash_s0_87():
    tokens, _ = lexer_tokens('a\\\\b')
    assert tokens == ['a\\b']

def test_parse_error_str_contains_filename_and_line_s0_88(tmp_path):
    p = write(tmp_path, 'machine h\nbogus v\n')
    with pytest.raises(NetrcParseError) as ei:
        netrc(p)
    s = str(ei.value)
    assert p in s
    assert 'line 2' in s
