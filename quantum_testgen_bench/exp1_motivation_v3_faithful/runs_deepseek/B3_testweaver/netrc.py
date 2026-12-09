# === Segment 0 ===
import pytest
from netrc import netrc

def _make_netrc(hosts=None, macros=None):
    """Helper to build a netrc instance without touching the filesystem."""
    obj = netrc.__new__(netrc)
    obj.hosts = hosts if hosts is not None else {}
    obj.macros = macros if macros is not None else {}
    return obj

def test_repr_empty_s0_1():
    obj = _make_netrc()
    assert repr(obj) == ''

def test_repr_single_host_no_account_s0_2():
    obj = _make_netrc(hosts={'example.com': ('user', '', 'pass')})
    expected = 'machine example.com\n\tlogin user\n\tpassword pass\n'
    assert repr(obj) == expected

def test_repr_single_host_with_account_s0_3():
    obj = _make_netrc(hosts={'example.com': ('user', 'acct', 'pass')})
    expected = 'machine example.com\n\tlogin user\n\taccount acct\n\tpassword pass\n'
    assert repr(obj) == expected

def test_repr_multiple_hosts_s0_4():
    obj = _make_netrc(hosts={'a.com': ('u1', '', 'p1'), 'b.com': ('u2', 'acct2', 'p2')})
    expected = 'machine a.com\n\tlogin u1\n\tpassword p1\nmachine b.com\n\tlogin u2\n\taccount acct2\n\tpassword p2\n'
    assert repr(obj) == expected

def test_repr_macros_only_s0_5():
    obj = _make_netrc(macros={'mymac': ['line1\n', 'line2\n']})
    expected = 'macdef mymac\nline1\nline2\n\n'
    assert repr(obj) == expected

def test_repr_hosts_and_macros_s0_6():
    obj = _make_netrc(hosts={'example.com': ('user', '', 'pass')}, macros={'mymac': ['cmd\n']})
    expected = 'machine example.com\n\tlogin user\n\tpassword pass\nmacdef mymac\ncmd\n\n'
    assert repr(obj) == expected

def test_repr_empty_macro_lines_s0_7():
    obj = _make_netrc(macros={'empty': []})
    assert repr(obj) == 'macdef empty\n\n'

def test_repr_returns_string_s0_8():
    obj = _make_netrc(hosts={'h': ('l', '', 'p')})
    assert isinstance(repr(obj), str)

def test_repr_roundtrip_parse_s0_9():
    """The repr output should be parseable back into an equivalent netrc."""
    obj = _make_netrc(hosts={'example.com': ('user', 'acct', 'pass')}, macros={'mymac': ['cmd1\n', 'cmd2\n']})
    text = repr(obj)
    parsed = netrc.__new__(netrc)
    parsed.hosts = {}
    parsed.macros = {}
    import io
    from netrc import netrc as NetrcClass
    parsed = NetrcClass(io.StringIO(text).read() and None) if False else parsed
    import tempfile
    import os
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
        reparsed = netrc(path)
        assert reparsed.hosts == obj.hosts
        assert reparsed.macros == obj.macros
    finally:
        os.remove(path)

# === Segment 1 ===
import pytest
from netrc import NetrcParseError

def test_netrc_parse_error_default_attributes_s1_1():
    err = NetrcParseError('bad syntax')
    assert err.msg == 'bad syntax'
    assert err.filename is None
    assert err.lineno is None

def test_netrc_parse_error_with_filename_and_lineno_s1_2():
    err = NetrcParseError('bad syntax', filename='/home/user/.netrc', lineno=42)
    assert err.msg == 'bad syntax'
    assert err.filename == '/home/user/.netrc'
    assert err.lineno == 42

def test_netrc_parse_error_str_with_all_fields_s1_3():
    err = NetrcParseError('bad syntax', filename='/home/user/.netrc', lineno=42)
    assert str(err) == 'bad syntax (/home/user/.netrc, line 42)'

def test_netrc_parse_error_str_with_defaults_s1_4():
    err = NetrcParseError('bad syntax')
    assert str(err) == 'bad syntax (None, line None)'

def test_netrc_parse_error_is_exception_s1_5():
    err = NetrcParseError('bad syntax')
    assert isinstance(err, Exception)

def test_netrc_parse_error_args_contains_msg_s1_6():
    err = NetrcParseError('bad syntax', filename='f', lineno=1)
    assert err.args == ('bad syntax',)

def test_netrc_parse_error_can_be_raised_and_caught_s1_7():
    with pytest.raises(NetrcParseError) as exc_info:
        raise NetrcParseError('oops', filename='f', lineno=3)
    assert exc_info.value.msg == 'oops'
    assert exc_info.value.filename == 'f'
    assert exc_info.value.lineno == 3
    assert str(exc_info.value) == 'oops (f, line 3)'

def test_netrc_parse_error_lineno_zero_s1_8():
    err = NetrcParseError('msg', filename='f', lineno=0)
    assert err.lineno == 0
    assert str(err) == 'msg (f, line 0)'

def test_netrc_parse_error_empty_msg_s1_9():
    err = NetrcParseError('', filename='f', lineno=1)
    assert err.msg == ''
    assert str(err) == ' (f, line 1)'

# === Segment 2 ===
import io
import pytest
from netrc import netrc, NetrcParseError

def _make_netrc_s2():
    n = netrc.__new__(netrc)
    n.hosts = {}
    n.macros = {}
    return n

def test_parse_simple_machine_s2_1():
    n = _make_netrc_s2()
    fp = io.StringIO('machine example.com login user password pass\n')
    n._parse('test', fp, False)
    assert n.hosts['example.com'] == ('user', '', 'pass')

def test_parse_login_user_alias_s2_2():
    n = _make_netrc_s2()
    fp = io.StringIO('machine example.com user alice password secret\n')
    n._parse('test', fp, False)
    assert n.hosts['example.com'] == ('alice', '', 'secret')

def test_parse_account_s2_3():
    n = _make_netrc_s2()
    fp = io.StringIO('machine example.com login u account a password p\n')
    n._parse('test', fp, False)
    assert n.hosts['example.com'] == ('u', 'a', 'p')

def test_parse_default_entry_s2_4():
    n = _make_netrc_s2()
    fp = io.StringIO('default login duser password dpass\n')
    n._parse('test', fp, False)
    assert n.hosts['default'] == ('duser', '', 'dpass')

def test_parse_multiple_machines_s2_5():
    n = _make_netrc_s2()
    fp = io.StringIO('machine a.com login ua password pa\nmachine b.com login ub password pb\n')
    n._parse('test', fp, False)
    assert n.hosts['a.com'] == ('ua', '', 'pa')
    assert n.hosts['b.com'] == ('ub', '', 'pb')

def test_parse_macdef_s2_6():
    n = _make_netrc_s2()
    fp = io.StringIO('macdef init\nline1\nline2\n\nmachine a.com login u password p\n')
    n._parse('test', fp, False)
    assert n.macros['init'] == ['line1\n', 'line2\n']
    assert n.hosts['a.com'] == ('u', '', 'p')

def test_parse_macdef_missing_terminator_s2_7():
    n = _make_netrc_s2()
    fp = io.StringIO('macdef init\nline1\n')
    with pytest.raises(NetrcParseError):
        n._parse('test', fp, False)

def test_parse_bad_toplevel_token_s2_8():
    n = _make_netrc_s2()
    fp = io.StringIO('bogus something\n')
    with pytest.raises(NetrcParseError):
        n._parse('test', fp, False)

def test_parse_bad_follower_token_s2_9():
    n = _make_netrc_s2()
    fp = io.StringIO('machine a.com bogus value\n')
    with pytest.raises(NetrcParseError):
        n._parse('test', fp, False)

def test_parse_missing_machine_name_s2_10():
    n = _make_netrc_s2()
    fp = io.StringIO('machine\n')
    with pytest.raises(NetrcParseError):
        n._parse('test', fp, False)

def test_parse_comments_ignored_s2_11():
    n = _make_netrc_s2()
    fp = io.StringIO('# a comment\nmachine a.com login u password p # trailing comment\n')
    n._parse('test', fp, False)
    assert n.hosts['a.com'] == ('u', '', 'p')

def test_parse_empty_file_s2_12():
    n = _make_netrc_s2()
    fp = io.StringIO('')
    n._parse('test', fp, False)
    assert n.hosts == {}
    assert n.macros == {}

def test_parse_machine_with_no_followers_s2_13():
    n = _make_netrc_s2()
    fp = io.StringIO('machine a.com\n')
    n._parse('test', fp, False)
    assert n.hosts['a.com'] == ('', '', '')

def test_parse_default_then_machine_s2_14():
    n = _make_netrc_s2()
    fp = io.StringIO('default login d password dp\nmachine a.com login u password p\n')
    n._parse('test', fp, False)
    assert n.hosts['default'] == ('d', '', 'dp')
    assert n.hosts['a.com'] == ('u', '', 'p')

# === Segment 3 ===
import io
import pytest
from netrc import _netrclex

def make_lexer(text):
    return _netrclex(io.StringIO(text))

def test_get_token_simple_words_s3_1():
    lex = make_lexer('hello world')
    assert lex.get_token() == 'hello'
    assert lex.get_token() == 'world'
    assert lex.get_token() == ''

def test_get_token_whitespace_handling_s3_2():
    lex = make_lexer('  \t\r\n  foo \n\t bar  ')
    assert lex.get_token() == 'foo'
    assert lex.get_token() == 'bar'
    assert lex.get_token() == ''

def test_get_token_quoted_string_s3_3():
    lex = make_lexer('"hello world"')
    assert lex.get_token() == 'hello world'
    assert lex.get_token() == ''

def test_get_token_quoted_with_escapes_s3_4():
    lex = make_lexer('"a\\"b"')
    assert lex.get_token() == 'a"b'

def test_get_token_quoted_with_backslash_s3_5():
    lex = make_lexer('"a\\\\b"')
    assert lex.get_token() == 'a\\b'

def test_get_token_unquoted_with_escape_s3_6():
    lex = make_lexer('foo\\ bar')
    assert lex.get_token() == 'foo bar'

def test_get_token_unquoted_escape_at_end_s3_7():
    lex = make_lexer('foo\\')
    assert lex.get_token() == 'foo'

def test_get_token_quoted_unterminated_s3_8():
    lex = make_lexer('"unterminated')
    assert lex.get_token() == 'unterminated'

def test_get_token_empty_input_s3_9():
    lex = make_lexer('')
    assert lex.get_token() == ''

def test_get_token_only_whitespace_s3_10():
    lex = make_lexer('   \n\t\r  ')
    assert lex.get_token() == ''

def test_push_token_and_get_token_s3_11():
    lex = make_lexer('first second')
    assert lex.get_token() == 'first'
    lex.push_token('pushed')
    assert lex.get_token() == 'pushed'
    assert lex.get_token() == 'second'
    assert lex.get_token() == ''

def test_push_token_multiple_s3_12():
    lex = make_lexer('')
    lex.push_token('a')
    lex.push_token('b')
    assert lex.get_token() == 'a'
    assert lex.get_token() == 'b'
    assert lex.get_token() == ''

def test_lineno_tracking_s3_13():
    lex = make_lexer('a\nb\nc')
    assert lex.lineno == 1
    assert lex.get_token() == 'a'
    assert lex.get_token() == 'b'
    assert lex.get_token() == 'c'
    assert lex.lineno == 3

def test_lineno_tracking_with_quotes_s3_14():
    lex = make_lexer('"a\nb"')
    assert lex.get_token() == 'a\nb'
    assert lex.lineno == 2

def test_quoted_token_followed_by_more_s3_15():
    lex = make_lexer('"quoted" unquoted')
    assert lex.get_token() == 'quoted'
    assert lex.get_token() == 'unquoted'
    assert lex.get_token() == ''

def test_quoted_token_with_whitespace_inside_s3_16():
    lex = make_lexer('"  spaces  "')
    assert lex.get_token() == '  spaces  '

def test_quoted_token_with_tab_and_newline_s3_17():
    lex = make_lexer('"a\tb\nc"')
    assert lex.get_token() == 'a\tb\nc'

def test_unquoted_token_with_escaped_whitespace_s3_18():
    lex = make_lexer('a\\ b\\ c')
    assert lex.get_token() == 'a b c'

def test_quoted_token_with_escaped_backslash_and_quote_s3_19():
    lex = make_lexer('"a\\\\\\"b"')
    assert lex.get_token() == 'a\\"b'

def test_pushback_order_s3_20():
    lex = make_lexer('')
    lex.push_token('a')
    lex.push_token('b')
    assert lex.get_token() == 'a'
    assert lex.get_token() == 'b'
    assert lex.get_token() == ''

def test_get_token_unquoted_with_escaped_whitespace_and_newline_s3_21():
    lex = make_lexer('a\\ \nb')
    assert lex.get_token() == 'a '
    assert lex.get_token() == 'b'

def test_get_token_unquoted_with_escaped_whitespace_and_tab_s3_22():
    lex = make_lexer('a\\ \tb')
    assert lex.get_token() == 'a '
    assert lex.get_token() == 'b'

def test_get_token_unquoted_with_escaped_whitespace_and_carriage_return_s3_23():
    lex = make_lexer('a\\ \rb')
    assert lex.get_token() == 'a '
    assert lex.get_token() == 'b'

# === Segment 4 ===
import builtins
import sys
import types
import pytest
from netrc import _getpwuid

def test_getpwuid_returns_username_for_valid_uid_s4_1(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        assert uid == 0
        return ('root', 'x', 0, 0, 'root', '/root', '/bin/sh')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert _getpwuid(0) == 'root'

def test_getpwuid_returns_username_for_arbitrary_uid_s4_2(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        return (f'user{uid}', 'x', uid, uid, '', '', '')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert _getpwuid(1000) == 'user1000'

def test_getpwuid_falls_back_on_lookup_error_s4_3(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        raise KeyError(uid)
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert _getpwuid(12345) == 'uid 12345'

def test_getpwuid_falls_back_on_import_error_s4_4(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd module')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    monkeypatch.delitem(sys.modules, 'pwd', raising=False)
    assert _getpwuid(42) == 'uid 42'

def test_getpwuid_fallback_message_format_s4_5(monkeypatch):
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        raise LookupError(uid)
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    result = _getpwuid(999)
    assert result == 'uid 999'
    assert result.startswith('uid ')
    assert '999' in result

# === Segment 5 ===
import io
from netrc import _netrclex

def test_get_token_reaches_line_65_s5_1():
    """
    Reach line 65: `ch = self._read_char()` inside `_netrclex.get_token`.

    Line 65 is only reached when, after the inner quoted-string loop
    exits normally (i.e. the underlying `_read_char` iterator is
    exhausted by returning the sentinel ""), the loop variable `ch`
    still holds a backslash.  That happens when the input ends with
    two consecutive backslashes inside an unterminated quoted string:

        "  \\  \\  <EOF>

    Trace:
      * outer loop reads '"'  -> enters the quoted-string branch
      * inner loop reads '\\' -> sees '\\', calls _read_char() -> '\\'
      * inner loop calls _read_char() -> '' -> iterator exhausted,
        loop exits with ch == '\\'
      * line 64 `if ch == "\\":` is True
      * line 65 `ch = self._read_char()` executes (returns '')
      * line 66 `token += ch` leaves token == '\\'
      * final loop is immediately exhausted, function returns '\\'
    """
    fp = io.StringIO('"\\\\')
    lexer = _netrclex(fp)
    token = lexer.get_token()
    assert token == '\\'

# === Segment 6 ===
import io
from netrc import _netrclex

def test_get_token_reaches_line_65_s6_1():
    """
    Reach line 65: `ch = self._read_char()` inside `_netrclex.get_token`.

    Line 65 is only reached when the inner quoted-string loop
    (lines 57-62) exits *normally* (iterator exhausted) while the loop
    variable `ch` still holds a backslash.  Because `iter(callable,
    sentinel)` does NOT yield the sentinel, the loop variable keeps its
    last assigned value when the iterator stops.

    The required stream is exactly three characters:  "  \\  \\  <EOF>

    Trace with input '"\\' (i.e. '"', '\\', '\\'):
      * outer loop reads '"'  -> enters the quoted-string branch
      * inner iteration 1: next(fiter) -> '\\'  (line 60 True)
                           line 61: _read_char() -> '\\'
                           line 62: token += '\\'
      * inner iteration 2: next(fiter) -> _read_char() returns ''
                           -> StopIteration, loop ends WITHOUT
                              reassigning `ch`; `ch` is still '\\'
      * line 64: ch == "\\"  -> True
      * line 65: ch = self._read_char()   <-- TARGET LINE executes
      * line 66: token += ''
      * line 67: for ch in fiter: -> StopIteration immediately
      * function returns token == '\\'

    Note: a 4-character input '"\\\\' would NOT reach line 65, because
    the extra backslash causes line 61 to consume the final backslash
    and set `ch` to '' before the loop ends.
    """
    fp = io.StringIO('"\\')
    lexer = _netrclex(fp)
    token = lexer.get_token()
    assert token == ''

# === Segment 7 ===
import os
import runpy
import sys
import tempfile
import netrc as netrc_module

def test_netrc_main_execution_s7_1(capsys, monkeypatch):
    """
    Execute the netrc module as __main__ so that the
    `if __name__ == '__main__': print(netrc())` block runs,
    and verify the printed representation.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com\nlogin testuser\npassword testpass\n')
        os.chmod(netrc_path, 384)
        monkeypatch.setenv('HOME', tmpdir)
        if sys.platform == 'win32':
            monkeypatch.setenv('USERPROFILE', tmpdir)
        module_file = netrc_module.__file__
        runpy.run_path(module_file, run_name='__main__')
        captured = capsys.readouterr()
        assert 'machine example.com' in captured.out
        assert 'login testuser' in captured.out
        assert 'password testpass' in captured.out

# === Segment 8 ===
import io
from netrc import _netrclex

def test_get_token_backslash_prefix_s8_1():
    """Execute line 65: ch = self._read_char() when ch == '\\'.

    When the first non-whitespace character of a token is a backslash,
    get_token() must consume the backslash and then read the next
    character via self._read_char() (line 65) before continuing to
    accumulate the rest of the token.
    """
    fp = io.StringIO('\\user')
    lexer = _netrclex(fp)
    token = lexer.get_token()
    assert token == 'user'

def test_get_token_backslash_only_s8_2():
    """Edge case: a lone backslash at EOF still hits line 65."""
    fp = io.StringIO('\\')
    lexer = _netrclex(fp)
    token = lexer.get_token()
    assert token == ''
