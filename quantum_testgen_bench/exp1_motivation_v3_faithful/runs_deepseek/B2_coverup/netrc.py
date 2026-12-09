# === Segment 0 ===
import netrc as netrc_module

def test_repr_with_hosts_and_macros_s0_1():
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {'example.com': ('user1', 'acct1', 'pass1'), 'other.com': ('user2', '', 'pass2')}
    n.macros = {'macro1': ['line one\n', 'line two\n'], 'macro2': ['single\n']}
    result = repr(n)
    expected = 'machine example.com\n\tlogin user1\n\taccount acct1\n\tpassword pass1\nmachine other.com\n\tlogin user2\n\tpassword pass2\nmacdef macro1\nline one\nline two\n\nmacdef macro2\nsingle\n\n'
    assert result == expected

def test_repr_empty_s0_2():
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {}
    n.macros = {}
    assert repr(n) == ''

def test_repr_hosts_only_no_account_s0_3():
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {'h': ('login', '', 'pw')}
    n.macros = {}
    assert repr(n) == 'machine h\n\tlogin login\n\tpassword pw\n'

def test_repr_macros_only_s0_4():
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {}
    n.macros = {'m': ['a\n', 'b\n']}
    assert repr(n) == 'macdef m\na\nb\n\n'

# === Segment 1 ===
import netrc

def test_authenticators_host_present_s1_1():
    n = netrc.netrc.__new__(netrc.netrc)
    n.hosts = {'example.com': ('user', 'acct', 'pass')}
    assert n.authenticators('example.com') == ('user', 'acct', 'pass')

def test_authenticators_default_fallback_s1_2():
    n = netrc.netrc.__new__(netrc.netrc)
    n.hosts = {'default': ('duser', 'dacct', 'dpass')}
    assert n.authenticators('missing.com') == ('duser', 'dacct', 'dpass')

def test_authenticators_none_s1_3():
    n = netrc.netrc.__new__(netrc.netrc)
    n.hosts = {'other.com': ('u', 'a', 'p')}
    assert n.authenticators('missing.com') is None

# === Segment 2 ===
import netrc
import pytest

def test_netrc_parse_error_init_and_str_s2_1():
    err = netrc.NetrcParseError('bad syntax', 'myfile.netrc', 42)
    assert err.msg == 'bad syntax'
    assert err.filename == 'myfile.netrc'
    assert err.lineno == 42
    assert str(err) == 'bad syntax (myfile.netrc, line 42)'
    assert isinstance(err, Exception)
    assert err.args == ('bad syntax',)

def test_netrc_parse_error_defaults_s2_2():
    err = netrc.NetrcParseError('oops')
    assert err.msg == 'oops'
    assert err.filename is None
    assert err.lineno is None
    assert str(err) == 'oops (None, line None)'
    assert err.args == ('oops',)

# === Segment 3 ===
import pytest
import netrc

def test_get_token_whitespace_and_quotes_s3_1(monkeypatch):
    lex = netrc._netrclex(None)
    chars = iter('  "hello world"  foo\\ bar  ')

    class FakeStream:

        def read(self, n):
            try:
                return next(chars)
            except StopIteration:
                return ''
    lex.instream = FakeStream()
    assert lex.get_token() == 'hello world'
    assert lex.get_token() == 'foo bar'
    assert lex.get_token() == ''

def test_get_token_escaped_quote_in_quotes_s3_2(monkeypatch):
    lex = netrc._netrclex(None)
    chars = iter('"a\\"b"')

    class FakeStream:

        def read(self, n):
            try:
                return next(chars)
            except StopIteration:
                return ''
    lex.instream = FakeStream()
    assert lex.get_token() == 'a"b'

def test_get_token_escaped_char_unquoted_s3_3(monkeypatch):
    lex = netrc._netrclex(None)
    chars = iter('a\\ b')

    class FakeStream:

        def read(self, n):
            try:
                return next(chars)
            except StopIteration:
                return ''
    lex.instream = FakeStream()
    assert lex.get_token() == 'a b'

def test_get_token_pushback_s3_4(monkeypatch):
    lex = netrc._netrclex(None)
    lex.push_token('pushed')
    assert lex.get_token() == 'pushed'
    assert lex.pushback == []

def test_get_token_whitespace_only_s3_5(monkeypatch):
    lex = netrc._netrclex(None)
    chars = iter('   \n\t\r ')

    class FakeStream:

        def read(self, n):
            try:
                return next(chars)
            except StopIteration:
                return ''
    lex.instream = FakeStream()
    assert lex.get_token() == ''

# === Segment 4 ===
import netrc

class _FakeStream:

    def __init__(self, text):
        self._chars = iter(text)

    def read(self, n):
        try:
            return next(self._chars)
        except StopIteration:
            return ''

def test_get_token_quote_then_whitespace_branch_s4_1():
    lex = netrc._netrclex(_FakeStream('"abc'))
    assert lex.get_token() == 'abc'

def test_get_token_escaped_char_after_quote_loop_s4_2():
    lex = netrc._netrclex(_FakeStream('"ab\\c'))
    assert lex.get_token() == 'abc'

# === Segment 5 ===
import builtins
import sys
import pytest
import netrc

def test_getpwuid_import_error_s5_1(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd module')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    monkeypatch.delitem(sys.modules, 'pwd', raising=False)
    assert netrc._getpwuid(1234) == 'uid 1234'

def test_getpwuid_lookup_error_s5_2(monkeypatch):
    fake_pwd = type(sys)('pwd')

    def getpwuid(uid):
        raise KeyError(uid)
    fake_pwd.getpwuid = getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert netrc._getpwuid(4321) == 'uid 4321'

def test_getpwuid_success_s5_3(monkeypatch):
    fake_pwd = type(sys)('pwd')
    fake_pwd.getpwuid = lambda uid: ('someuser', 'x', uid, 'gid', 'gecos', '/home', '/bin/sh')
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert netrc._getpwuid(7) == 'someuser'

# === Segment 6 ===
import netrc
import builtins

def test_unicode_decode_error_fallback_s6_1(tmp_path, monkeypatch):
    content = 'machine example.com login user password péssword\n'
    raw = content.encode('latin-1')
    netrc_file = tmp_path / 'test.netrc'
    netrc_file.write_bytes(raw)
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        encoding = kwargs.get('encoding')
        if encoding == 'locale':
            kwargs = dict(kwargs)
            kwargs['encoding'] = 'latin-1'
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)
    n = netrc.netrc(str(netrc_file))
    assert 'example.com' in n.hosts
    login, account, password = n.authenticators('example.com')
    assert login == 'user'
    assert password == 'péssword'

def test_unicode_decode_error_fallback_default_netrc_s6_2(tmp_path, monkeypatch):
    content = 'machine example.org login bob password sécret\n'
    raw = content.encode('latin-1')
    home = tmp_path / 'home'
    home.mkdir()
    netrc_file = home / '.netrc'
    netrc_file.write_bytes(raw)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        encoding = kwargs.get('encoding')
        if encoding == 'locale':
            kwargs = dict(kwargs)
            kwargs['encoding'] = 'latin-1'
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', fake_open)
    n = netrc.netrc()
    assert 'example.org' in n.hosts
    login, account, password = n.authenticators('example.org')
    assert login == 'bob'
    assert password == 'sécret'

# === Segment 7 ===
import io
import netrc

def test_netrclex_unquoted_leading_backslash_escape_s7_1():
    lex = netrc._netrclex(io.StringIO('\\ab cd'))
    assert lex.get_token() == 'ab'
    assert lex.get_token() == 'cd'
    assert lex.get_token() == ''

def test_netrclex_unquoted_leading_backslash_escapes_space_s7_2():
    lex = netrc._netrclex(io.StringIO('\\ ab'))
    assert lex.get_token() == ' ab'
    assert lex.get_token() == ''

def test_netrclex_unquoted_backslash_escape_s7_3():
    lex = netrc._netrclex(io.StringIO('ab\\cd ef'))
    assert lex.get_token() == 'abcd'
    assert lex.get_token() == 'ef'
    assert lex.get_token() == ''

def test_netrclex_quoted_backslash_escape_s7_4():
    lex = netrc._netrclex(io.StringIO('"a\\"b" c'))
    assert lex.get_token() == 'a"b'
    assert lex.get_token() == 'c'
    assert lex.get_token() == ''

def test_netrclex_pushback_s7_5():
    lex = netrc._netrclex(io.StringIO('hello world'))
    tok = lex.get_token()
    assert tok == 'hello'
    lex.push_token(tok)
    assert lex.get_token() == 'hello'
    assert lex.get_token() == 'world'
    assert lex.get_token() == ''

def test_netrclex_lineno_tracking_s7_6():
    lex = netrc._netrclex(io.StringIO('a\nb'))
    assert lex.get_token() == 'a'
    assert lex.lineno == 2
    assert lex.get_token() == 'b'
    assert lex.get_token() == ''
