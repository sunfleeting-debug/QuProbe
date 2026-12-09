# === Segment 0 ===
import pytest
from netrc import netrc

def test_repr_empty_s0_1():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    assert repr(n) == ''

def test_repr_hosts_without_account_s0_2():
    n = netrc.__new__(netrc)
    n.hosts = {'example.com': ('user', '', 'pass')}
    n.macros = {}
    expected = 'machine example.com\n\tlogin user\n\tpassword pass\n'
    assert repr(n) == expected

def test_repr_hosts_with_account_s0_3():
    n = netrc.__new__(netrc)
    n.hosts = {'example.com': ('user', 'acct', 'pass')}
    n.macros = {}
    expected = 'machine example.com\n\tlogin user\n\taccount acct\n\tpassword pass\n'
    assert repr(n) == expected

def test_repr_multiple_hosts_s0_4():
    n = netrc.__new__(netrc)
    n.hosts = {'a.com': ('u1', '', 'p1'), 'b.com': ('u2', 'a2', 'p2')}
    n.macros = {}
    expected = 'machine a.com\n\tlogin u1\n\tpassword p1\nmachine b.com\n\tlogin u2\n\taccount a2\n\tpassword p2\n'
    assert repr(n) == expected

def test_repr_macros_s0_5():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {'mymac': ['line1\n', 'line2\n']}
    expected = 'macdef mymac\nline1\nline2\n\n'
    assert repr(n) == expected

def test_repr_hosts_and_macros_s0_6():
    n = netrc.__new__(netrc)
    n.hosts = {'h.com': ('u', 'a', 'p')}
    n.macros = {'m': ['x\n']}
    expected = 'machine h.com\n\tlogin u\n\taccount a\n\tpassword p\nmacdef m\nx\n\n'
    assert repr(n) == expected

def test_repr_multiple_macros_s0_7():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {'m1': ['a\n'], 'm2': ['b\n', 'c\n']}
    expected = 'macdef m1\na\n\nmacdef m2\nb\nc\n\n'
    assert repr(n) == expected

# === Segment 1 ===
import os
import builtins
import pytest
from netrc import netrc, NetrcParseError

def _write_netrc(path, content, encoding='utf-8'):
    with open(path, 'w', encoding=encoding) as f:
        f.write(content)

def test_init_with_explicit_file_utf8_s1_1(tmp_path):
    """Cover lines 81, 84, 85, 86, 87, 88 (file is not None, utf-8 path)."""
    p = tmp_path / 'my.netrc'
    _write_netrc(p, 'machine example.com login alice password secret\n')
    n = netrc(str(p))
    assert n.hosts == {'example.com': ('alice', '', 'secret')}
    assert n.macros == {}

def test_init_with_default_file_s1_2(tmp_path, monkeypatch):
    """Cover lines 81, 82, 83, 84, 85, 86, 87, 88 (file is None -> default path)."""
    home = tmp_path / 'home'
    home.mkdir()
    netrc_path = home / '.netrc'
    _write_netrc(netrc_path, 'machine default.example login bob password pw\n')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(os.path, 'expanduser', lambda p: str(home) if p == '~' else p)
    n = netrc()
    assert n.hosts == {'default.example': ('bob', '', 'pw')}
    assert n.macros == {}

def test_init_unicode_decode_error_fallback_s1_3(tmp_path, monkeypatch):
    """Cover lines 89, 90, 91 (UnicodeDecodeError -> locale fallback).

    Force the utf-8 open to raise UnicodeDecodeError so the fallback path
    is exercised deterministically, regardless of platform locale.
    """
    p = tmp_path / 'latin.netrc'
    _write_netrc(p, 'machine caf.example login carol password pass\n')
    real_open = builtins.open
    state = {'first': True}

    def fake_open(file, *args, **kwargs):
        if kwargs.get('encoding') == 'utf-8' and state['first']:
            state['first'] = False
            raise UnicodeDecodeError('utf-8', b'\xe9', 0, 1, 'invalid')
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)
    n = netrc(str(p))
    assert n.hosts == {'caf.example': ('carol', '', 'pass')}
    assert n.macros == {}

def test_init_unicode_decode_error_fallback_uses_locale_encoding_s1_4(tmp_path, monkeypatch):
    """Cover lines 89, 90, 91 and assert the fallback opens with encoding='locale'."""
    p = tmp_path / 'latin2.netrc'
    _write_netrc(p, 'machine caf.example login carol password pass\n')
    real_open = builtins.open
    opened_encodings = []
    state = {'first': True}

    def tracking_open(file, *args, **kwargs):
        enc = kwargs.get('encoding')
        if enc is not None:
            opened_encodings.append(enc)
        if enc == 'utf-8' and state['first']:
            state['first'] = False
            raise UnicodeDecodeError('utf-8', b'\xe9', 0, 1, 'invalid')
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', tracking_open)
    n = netrc(str(p))
    assert 'utf-8' in opened_encodings
    assert 'locale' in opened_encodings
    assert 'caf.example' in n.hosts

def test_init_missing_file_raises_s1_5(tmp_path):
    """Cover lines 86, 87 (open raises FileNotFoundError)."""
    missing = tmp_path / 'does_not_exist.netrc'
    with pytest.raises(FileNotFoundError):
        netrc(str(missing))

def test_init_parse_error_propagates_s1_6(tmp_path):
    """Cover lines 86, 87, 88 (parse error propagates from _parse)."""
    p = tmp_path / 'bad.netrc'
    _write_netrc(p, 'machine\n')
    with pytest.raises(NetrcParseError):
        netrc(str(p))

# === Segment 2 ===
import os
import tempfile
import pytest
from netrc import netrc

def _write_netrc_s2(content):
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    return path

def test_authenticators_host_present_s2_1():
    path = _write_netrc_s2('machine example.com login alice password secret\n')
    try:
        n = netrc(path)
        assert n.authenticators('example.com') == ('alice', '', 'secret')
    finally:
        os.remove(path)

def test_authenticators_default_fallback_s2_2():
    path = _write_netrc_s2('machine example.com login alice password secret\ndefault login bob password fallback\n')
    try:
        n = netrc(path)
        assert n.authenticators('unknown.host') == ('bob', '', 'fallback')
    finally:
        os.remove(path)

def test_authenticators_none_when_missing_s2_3():
    path = _write_netrc_s2('machine example.com login alice password secret\n')
    try:
        n = netrc(path)
        assert n.authenticators('unknown.host') is None
    finally:
        os.remove(path)

# === Segment 3 ===
import pytest
from netrc import NetrcParseError

def test_netrc_parse_error_str_with_all_fields_s3_1():
    err = NetrcParseError('bad token', filename='myfile.netrc', lineno=42)
    assert str(err) == 'bad token (myfile.netrc, line 42)'

def test_netrc_parse_error_str_with_defaults_s3_2():
    err = NetrcParseError('oops')
    assert str(err) == 'oops (None, line None)'

def test_netrc_parse_error_str_with_filename_only_s3_3():
    err = NetrcParseError('msg', filename='f')
    assert str(err) == 'msg (f, line None)'

def test_netrc_parse_error_str_with_lineno_only_s3_4():
    err = NetrcParseError('msg', lineno=7)
    assert str(err) == 'msg (None, line 7)'

def test_netrc_parse_error_attributes_and_exception_args_s3_5():
    err = NetrcParseError('hello', filename='fn', lineno=3)
    assert err.msg == 'hello'
    assert err.filename == 'fn'
    assert err.lineno == 3
    assert err.args == ('hello',)
    assert isinstance(err, Exception)

# === Segment 4 ===
import os
import stat
import pytest
from netrc import netrc, NetrcParseError

def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content, encoding='utf-8')
    return str(p)

def test_comment_lines_and_blank_comment_s4_1(tmp_path):
    content = '# a full comment line\nmachine host1\nlogin user1\npassword pass1\n#\nmachine host2\nlogin user2\npassword pass2\n'
    path = _write(tmp_path, 'netrc1', content)
    n = netrc(path)
    assert n.hosts['host1'] == ('user1', '', 'pass1')
    assert n.hosts['host2'] == ('user2', '', 'pass2')

def test_macdef_parsing_s4_2(tmp_path):
    content = 'macdef mymacro\nline one\nline two\n\nmachine host1\nlogin user1\npassword pass1\n'
    path = _write(tmp_path, 'netrc2', content)
    n = netrc(path)
    assert n.macros['mymacro'] == ['line one\n', 'line two\n']
    assert n.hosts['host1'] == ('user1', '', 'pass1')

def test_macdef_missing_terminator_s4_3(tmp_path):
    content = 'macdef mymacro\nline one\nline two\n'
    path = _write(tmp_path, 'netrc3', content)
    with pytest.raises(NetrcParseError) as exc:
        netrc(path)
    assert 'Macro definition missing null line terminator.' in str(exc.value)

def test_bad_toplevel_token_s4_4(tmp_path):
    content = 'bogus_token\n'
    path = _write(tmp_path, 'netrc4', content)
    with pytest.raises(NetrcParseError) as exc:
        netrc(path)
    assert 'bad toplevel token' in str(exc.value)

def test_follower_comment_lines_s4_5(tmp_path):
    content = 'machine host1\n# a comment inside entry\nlogin user1\n#\npassword pass1\n'
    path = _write(tmp_path, 'netrc5', content)
    n = netrc(path)
    assert n.hosts['host1'] == ('user1', '', 'pass1')

def test_account_token_s4_6(tmp_path):
    content = 'machine host1\nlogin user1\naccount acct1\npassword pass1\n'
    path = _write(tmp_path, 'netrc6', content)
    n = netrc(path)
    assert n.hosts['host1'] == ('user1', 'acct1', 'pass1')

def test_bad_follower_token_s4_7(tmp_path):
    content = 'machine host1\nlogin user1\nbogus_follower value\n'
    path = _write(tmp_path, 'netrc7', content)
    with pytest.raises(NetrcParseError) as exc:
        netrc(path)
    assert 'bad follower token' in str(exc.value)

def test_default_entry_s4_8(tmp_path):
    content = 'default\nlogin user1\npassword pass1\n'
    path = _write(tmp_path, 'netrc8', content)
    n = netrc(path)
    assert n.hosts['default'] == ('user1', '', 'pass1')

def test_missing_entryname_s4_9(tmp_path):
    content = 'machine\n'
    path = _write(tmp_path, 'netrc9', content)
    with pytest.raises(NetrcParseError) as exc:
        netrc(path)
    assert 'missing' in str(exc.value)

# === Segment 5 ===
import io
import pytest
from netrc import _netrclex

def test_get_token_whitespace_continue_s5_1():
    lex = _netrclex(io.StringIO('   \t\n  token'))
    assert lex.get_token() == 'token'

def test_get_token_quoted_string_s5_2():
    lex = _netrclex(io.StringIO('"hello world"'))
    assert lex.get_token() == 'hello world'

def test_get_token_quoted_escape_s5_3():
    lex = _netrclex(io.StringIO('"a\\"b"'))
    assert lex.get_token() == 'a"b'

def test_get_token_unquoted_escape_s5_4():
    lex = _netrclex(io.StringIO('a\\ b'))
    assert lex.get_token() == 'a b'

def test_get_token_unquoted_escape_in_loop_s5_5():
    lex = _netrclex(io.StringIO('ab\\ cd'))
    assert lex.get_token() == 'ab cd'

def test_get_token_pushback_s5_6():
    lex = _netrclex(io.StringIO('ignored'))
    lex.push_token('pushed')
    assert lex.get_token() == 'pushed'
    assert lex.get_token() == 'ignored'

def test_get_token_empty_s5_7():
    lex = _netrclex(io.StringIO(''))
    assert lex.get_token() == ''

def test_get_token_quoted_unterminated_s5_8():
    lex = _netrclex(io.StringIO('"unterminated'))
    assert lex.get_token() == 'unterminated'

# === Segment 6 ===
import builtins
import importlib
import sys
import types
import netrc as netrc_module

def test_getpwuid_import_error_returns_uid_string_s6_1(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd module')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    monkeypatch.delitem(sys.modules, 'pwd', raising=False)
    result = netrc_module._getpwuid(1234)
    assert result == 'uid 1234'

def test_getpwuid_lookup_error_returns_uid_string_s6_2(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        raise LookupError('no such user')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    result = netrc_module._getpwuid(5678)
    assert result == 'uid 5678'

def test_getpwuid_success_returns_username_s6_3(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        assert uid == 42
        return ('alice', 'x', 42, 42, '/home/alice', '/bin/sh')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    result = netrc_module._getpwuid(42)
    assert result == 'alice'

# === Segment 7 ===
import io
import pytest
from netrc import _netrclex

def test_get_token_leading_backslash_outside_quotes_s7_1():
    lex = _netrclex(io.StringIO('\\a b'))
    assert lex.get_token() == 'a'

def test_get_token_leading_backslash_then_whitespace_s7_2():
    lex = _netrclex(io.StringIO('\\  x'))
    assert lex.get_token() == ' '
    assert lex.get_token() == 'x'

def test_get_token_leading_backslash_at_eof_s7_3():
    lex = _netrclex(io.StringIO('\\'))
    assert lex.get_token() == ''

# === Segment 8 ===
import os
import stat
import types
import pytest
import netrc as netrc_module
from netrc import netrc, NetrcParseError

def _make_fake_fp():
    """Create a fake file object whose fileno() returns a dummy value."""

    class FakeFP:

        def fileno(self):
            return 0
    return FakeFP()

def _make_stat(uid, mode):
    """Create a stat-like object with all attributes os.fstat would provide."""
    return os.stat_result((mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))

def test_security_check_owner_mismatch_s8_1(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    fake_stat = _make_stat(12345, stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setattr(os, 'fstat', lambda fd: fake_stat)
    monkeypatch.setattr(netrc_module.os, 'getuid', lambda: 54321, raising=False)

    def fake_getpwuid(uid):
        return f'user{uid}'
    monkeypatch.setattr(netrc_module, '_getpwuid', fake_getpwuid)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    with pytest.raises(NetrcParseError) as excinfo:
        n._security_check(fp, default_netrc=True, login='someuser')
    msg = str(excinfo.value)
    assert 'user12345' in msg
    assert 'user54321' in msg
    assert 'does not match' in msg

def test_security_check_permissive_mode_s8_2(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    fake_stat = _make_stat(1000, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP)
    monkeypatch.setattr(os, 'fstat', lambda fd: fake_stat)
    monkeypatch.setattr(netrc_module.os, 'getuid', lambda: 1000, raising=False)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    with pytest.raises(NetrcParseError) as excinfo:
        n._security_check(fp, default_netrc=True, login='someuser')
    msg = str(excinfo.value)
    assert 'access too permissive' in msg
    assert 'restrict access to only' in msg

def test_security_check_skipped_when_not_default_s8_3(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    called = {'fstat': False}

    def fake_fstat(fd):
        called['fstat'] = True
        return _make_stat(1, 0)
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    n._security_check(fp, default_netrc=False, login='someuser')
    assert called['fstat'] is False

def test_security_check_skipped_for_anonymous_s8_4(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    called = {'fstat': False}

    def fake_fstat(fd):
        called['fstat'] = True
        return _make_stat(1, 0)
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    n._security_check(fp, default_netrc=True, login='anonymous')
    assert called['fstat'] is False

def test_security_check_skipped_when_cannot_check_s8_5(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: False)
    called = {'fstat': False}

    def fake_fstat(fd):
        called['fstat'] = True
        return _make_stat(1, 0)
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    n._security_check(fp, default_netrc=True, login='someuser')
    assert called['fstat'] is False

def test_security_check_ok_s8_6(monkeypatch):
    monkeypatch.setattr(netrc_module, '_can_security_check', lambda: True)
    fake_stat = _make_stat(1000, stat.S_IRUSR | stat.S_IWUSR)
    monkeypatch.setattr(os, 'fstat', lambda fd: fake_stat)
    monkeypatch.setattr(netrc_module.os, 'getuid', lambda: 1000, raising=False)
    n = netrc.__new__(netrc)
    fp = _make_fake_fp()
    n._security_check(fp, default_netrc=True, login='someuser')
