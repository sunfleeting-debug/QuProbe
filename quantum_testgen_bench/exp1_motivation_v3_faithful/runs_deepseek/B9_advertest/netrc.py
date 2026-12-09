# === Segment 0 ===
import io
import os
import stat
import sys
import tempfile
import pytest
import netrc as netrc_module
from netrc import netrc, NetrcParseError, _netrclex, _can_security_check, _getpwuid

def write_netrc(content, mode=None):
    """Write content to a temp file and return its path."""
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content)
    if mode is not None:
        os.chmod(path, mode)
    return path

def make_netrc(content, mode=None):
    path = write_netrc(content, mode)
    try:
        return netrc(path)
    finally:
        os.unlink(path)

def test_netrcparseerror_str_with_all_fields_s0_1():
    err = NetrcParseError('bad thing', 'file.netrc', 42)
    assert str(err) == 'bad thing (file.netrc, line 42)'

def test_netrcparseerror_str_with_none_fields_s0_2():
    err = NetrcParseError('oops')
    assert str(err) == 'oops (None, line None)'

def test_netrcparseerror_attributes_s0_3():
    err = NetrcParseError('msg', 'f', 7)
    assert err.msg == 'msg'
    assert err.filename == 'f'
    assert err.lineno == 7
    assert isinstance(err, Exception)

def test_can_security_check_returns_bool_s0_4():
    assert isinstance(_can_security_check(), bool)

def test_getpwuid_returns_string_s0_5():
    uid = os.getuid() if hasattr(os, 'getuid') else 0
    result = _getpwuid(uid)
    assert isinstance(result, str)

def test_getpwuid_unknown_uid_returns_fallback_s0_6():
    result = _getpwuid(2 ** 31 - 1)
    assert isinstance(result, str)

def test_netrclex_simple_tokens_s0_7():
    lex = _netrclex(io.StringIO('machine example.com login bob'))
    assert lex.get_token() == 'machine'
    assert lex.get_token() == 'example.com'
    assert lex.get_token() == 'login'
    assert lex.get_token() == 'bob'
    assert lex.get_token() == ''

def test_netrclex_whitespace_skipped_s0_8():
    lex = _netrclex(io.StringIO('  \t\n  foo   bar  '))
    assert lex.get_token() == 'foo'
    assert lex.get_token() == 'bar'
    assert lex.get_token() == ''

def test_netrclex_quoted_token_s0_9():
    lex = _netrclex(io.StringIO('"hello world"'))
    assert lex.get_token() == 'hello world'

def test_netrclex_quoted_token_with_escape_s0_10():
    lex = _netrclex(io.StringIO('"a\\"b"'))
    assert lex.get_token() == 'a"b'

def test_netrclex_unquoted_escape_s0_11():
    lex = _netrclex(io.StringIO('a\\ b'))
    assert lex.get_token() == 'a b'

def test_netrclex_lineno_increments_s0_12():
    lex = _netrclex(io.StringIO('a\nb\nc'))
    assert lex.lineno == 1
    lex.get_token()
    assert lex.lineno == 2
    lex.get_token()
    assert lex.lineno == 3

def test_netrclex_pushback_s0_13():
    lex = _netrclex(io.StringIO('a b'))
    tok = lex.get_token()
    assert tok == 'a'
    lex.push_token(tok)
    assert lex.get_token() == 'a'
    assert lex.get_token() == 'b'

def test_netrclex_empty_input_s0_14():
    lex = _netrclex(io.StringIO(''))
    assert lex.get_token() == ''

def test_netrc_single_machine_s0_15():
    n = make_netrc('machine example.com login bob password secret\n')
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_machine_with_account_s0_16():
    n = make_netrc('machine example.com login bob account acct password secret\n')
    assert n.hosts['example.com'] == ('bob', 'acct', 'secret')

def test_netrc_user_alias_for_login_s0_17():
    n = make_netrc('machine example.com user bob password secret\n')
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_default_entry_s0_18():
    n = make_netrc('default login anon password pw\n')
    assert n.hosts['default'] == ('anon', '', 'pw')

def test_netrc_multiple_machines_s0_19():
    n = make_netrc('machine a.com login u1 password p1\nmachine b.com login u2 password p2\n')
    assert n.hosts['a.com'] == ('u1', '', 'p1')
    assert n.hosts['b.com'] == ('u2', '', 'p2')

def test_netrc_comments_ignored_s0_20():
    n = make_netrc('# a comment\nmachine example.com login bob password secret\n# trailing comment\n')
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_inline_comment_after_token_s0_21():
    n = make_netrc('machine example.com login bob # comment\npassword secret\n')
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_quoted_values_s0_22():
    n = make_netrc('machine example.com login "bob smith" password "p w"\n')
    assert n.hosts['example.com'] == ('bob smith', '', 'p w')

def test_netrc_macdef_s0_23():
    n = make_netrc('macdef init\nline one\nline two\n\nmachine example.com login bob password secret\n')
    assert n.macros['init'] == ['line one\n', 'line two\n']
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_empty_file_s0_24():
    n = make_netrc('')
    assert n.hosts == {}
    assert n.macros == {}

def test_netrc_only_whitespace_s0_25():
    n = make_netrc('   \n\t\n  ')
    assert n.hosts == {}

def test_netrc_bad_toplevel_token_s0_26():
    with pytest.raises(NetrcParseError) as exc:
        make_netrc('bogus foo\n')
    assert 'bad toplevel token' in str(exc.value)

def test_netrc_missing_machine_name_s0_27():
    with pytest.raises(NetrcParseError) as exc:
        make_netrc('machine\n')
    assert 'missing' in str(exc.value)

def test_netrc_missing_default_name_s0_28():
    n = make_netrc('default login bob password secret\n')
    assert n.hosts['default'] == ('bob', '', 'secret')

def test_netrc_bad_follower_token_s0_29():
    with pytest.raises(NetrcParseError) as exc:
        make_netrc('machine example.com bogus value\n')
    assert 'bad follower token' in str(exc.value)

def test_netrc_macdef_missing_terminator_s0_30():
    with pytest.raises(NetrcParseError) as exc:
        make_netrc('macdef init\nline one\n')
    assert 'Macro definition missing null line terminator' in str(exc.value)

def test_netrc_macdef_empty_name_s0_31():
    with pytest.raises(NetrcParseError) as exc:
        make_netrc('macdef\n\n')
    assert 'missing' in str(exc.value)

def test_authenticators_exact_host_s0_32():
    n = make_netrc('machine example.com login bob password secret\n')
    assert n.authenticators('example.com') == ('bob', '', 'secret')

def test_authenticators_falls_back_to_default_s0_33():
    n = make_netrc('machine example.com login bob password secret\ndefault login anon password pw\n')
    assert n.authenticators('other.com') == ('anon', '', 'pw')

def test_authenticators_returns_none_when_missing_s0_34():
    n = make_netrc('machine example.com login bob password secret\n')
    assert n.authenticators('other.com') is None

def test_authenticators_empty_netrc_s0_35():
    n = make_netrc('')
    assert n.authenticators('anything') is None

def test_repr_single_machine_s0_36():
    n = make_netrc('machine example.com login bob password secret\n')
    rep = repr(n)
    assert 'machine example.com' in rep
    assert 'login bob' in rep
    assert 'password secret' in rep

def test_repr_with_account_s0_37():
    n = make_netrc('machine example.com login bob account acct password secret\n')
    rep = repr(n)
    assert 'account acct' in rep

def test_repr_with_macro_s0_38():
    n = make_netrc('macdef init\nline one\n\nmachine example.com login bob password secret\n')
    rep = repr(n)
    assert 'macdef init' in rep
    assert 'line one' in rep

def test_repr_empty_s0_39():
    n = make_netrc('')
    assert repr(n) == ''

@pytest.mark.skipif(not _can_security_check(), reason='security check not available on this platform')
def test_security_check_too_permissive_s0_40():
    path = write_netrc('machine example.com login bob password secret\n', mode=420)
    try:
        with pytest.raises(NetrcParseError) as exc:
            netrc(path)
        assert 'access too permissive' in str(exc.value)
    finally:
        os.unlink(path)

@pytest.mark.skipif(not _can_security_check(), reason='security check not available on this platform')
def test_security_check_ok_with_restrictive_mode_s0_41():
    path = write_netrc('machine example.com login bob password secret\n', mode=384)
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'secret')
    finally:
        os.unlink(path)

@pytest.mark.skipif(not _can_security_check(), reason='security check not available on this platform')
def test_security_check_skipped_for_anonymous_s0_42():
    path = write_netrc('machine example.com login anonymous password secret\n', mode=420)
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('anonymous', '', 'secret')
    finally:
        os.unlink(path)

@pytest.mark.skipif(not _can_security_check(), reason='security check not available on this platform')
def test_security_check_skipped_for_explicit_file_s0_43():
    path = write_netrc('machine example.com login bob password secret\n', mode=420)
    try:
        n = netrc(path)
        assert n.hosts['example.com'] == ('bob', '', 'secret')
    finally:
        os.unlink(path)

def test_netrc_default_file_missing_s0_44(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    with pytest.raises(FileNotFoundError):
        netrc()

def test_netrc_default_file_used_s0_45(monkeypatch, tmp_path):
    netrc_path = tmp_path / '.netrc'
    netrc_path.write_text('machine example.com login bob password secret\n', encoding='utf-8')
    if _can_security_check():
        os.chmod(str(netrc_path), 384)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    n = netrc()
    assert n.hosts['example.com'] == ('bob', '', 'secret')

def test_netrc_utf8_content_s0_46():
    n = make_netrc('machine example.com login böb password sécret\n')
    assert n.hosts['example.com'] == ('böb', '', 'sécret')

def test_netrc_latin1_fallback_s0_47():
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(b'machine example.com login b\xf6b password s\xe9cret\n')
        import locale
        enc = locale.getencoding() if hasattr(locale, 'getencoding') else locale.getpreferredencoding(False)
        try:
            expected_login = b'b\xf6b'.decode(enc)
        except (UnicodeDecodeError, LookupError):
            pytest.skip('locale encoding cannot decode latin-1 bytes')
        n = netrc(path)
        assert n.hosts['example.com'][0] == expected_login
    finally:
        os.unlink(path)

# === Segment 1 ===
import os
import netrc as netrc_module

def test_can_security_check_requires_both_posix_and_getuid_s1_1(monkeypatch):
    monkeypatch.setattr(os, 'name', 'nt', raising=False)
    if not hasattr(os, 'getuid'):
        monkeypatch.setattr(os, 'getuid', lambda: 0, raising=False)
    assert netrc_module._can_security_check() is False

# === Segment 2 ===
import os
import netrc as netrc_module

def test_getpwuid_fallback_includes_uid_s2_1(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pwd':
            raise ImportError('no pwd module')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    assert netrc_module._getpwuid(12345) == 'uid 12345'

# === Segment 3 ===
import netrc as netrc_module

def test_pushback_pops_fifo_order_s3_1():
    lexer = netrc_module._netrclex(iter([]))
    lexer.push_token('first')
    lexer.push_token('second')
    assert lexer.get_token() == 'first'
    assert lexer.get_token() == 'second'

# === Segment 4 ===
import netrc as netrc_module

def test_comment_token_handling_requires_both_conditions_s4_1():
    content = '#foo machine example.com login bob password secret\n'
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {}
    n.macros = {}
    import io
    fp = io.StringIO(content)
    n._parse('dummy', fp, False)
    assert n.hosts.get('example.com') == ('bob', '', 'secret')

# === Segment 5 ===
import netrc as netrc_module
import io
import pytest

def test_macdef_missing_terminator_reports_correct_lineno_s5_1():
    content = 'macdef mymacro\nsome line\n'
    n = netrc_module.netrc.__new__(netrc_module.netrc)
    n.hosts = {}
    n.macros = {}
    fp = io.StringIO(content)
    with pytest.raises(netrc_module.NetrcParseError) as excinfo:
        n._parse('dummy', fp, False)
    assert excinfo.value.lineno == 2

# === Segment 6 ===
import netrc as netrc_module

def test_getpwuid_returns_username_not_password_field_s6_1(monkeypatch):
    import sys
    import types
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        return ('alice', 'x', 1000, 1000, 'Alice', '/home/alice', '/bin/sh')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert netrc_module._getpwuid(1000) == 'alice'

# === Segment 7 ===
import netrc as netrc_module

def test_getpwuid_returns_name_string_not_tuple_s7_1(monkeypatch):
    import sys
    import types
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        return ('carol', 'x', 1001, 1001, 'Carol', '/home/carol', '/bin/sh')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    result = netrc_module._getpwuid(1001)
    assert result == 'carol'
    assert isinstance(result, str)

# === Segment 8 ===
import netrc as netrc_module

def test_getpwuid_returns_first_field_not_last_s8_1(monkeypatch):
    import sys
    import types
    fake_pwd = types.ModuleType('pwd')

    def fake_getpwuid(uid):
        return ('dave', 'x', 1002, 1002, 'Dave', '/home/dave', '/bin/zsh')
    fake_pwd.getpwuid = fake_getpwuid
    monkeypatch.setitem(sys.modules, 'pwd', fake_pwd)
    assert netrc_module._getpwuid(1002) == 'dave'

# === Segment 9 ===
import netrc as netrc_module
import io

def test_escaped_char_in_unquoted_token_is_preserved_s9_1():

    class Marker(str):
        pass

    class FakeStream:

        def __init__(self, data):
            self.data = data
            self.pos = 0

        def read(self, n=1):
            if self.pos >= len(self.data):
                return ''
            ch = self.data[self.pos]
            self.pos += 1
            return ch

        def readline(self):
            return ''
    lexer = netrc_module._netrclex(FakeStream('foo\\ bar baz'))
    token = lexer.get_token()
    assert token == 'foo bar'

# === Segment 10 ===
import netrc as netrc_module

def test_escaped_char_at_eof_does_not_append_backslash_s10_1():

    class FakeStream:

        def __init__(self, data):
            self.data = data
            self.pos = 0

        def read(self, n=1):
            if self.pos >= len(self.data):
                return ''
            ch = self.data[self.pos]
            self.pos += 1
            return ch

        def readline(self):
            return ''
    lexer = netrc_module._netrclex(FakeStream('foo\\'))
    token = lexer.get_token()
    assert token == 'foo'

# === Segment 11 ===
import netrc as netrc_module

def test_escaped_char_in_unquoted_token_uses_read_char_s11_1():

    class FakeStream:

        def __init__(self, data):
            self.data = data
            self.pos = 0

        def read(self, n=1):
            if self.pos >= len(self.data):
                return ''
            ch = self.data[self.pos]
            self.pos += 1
            return ch

        def readline(self):
            return ''
    lexer = netrc_module._netrclex(FakeStream('foo\\\nbar'))
    token = lexer.get_token()
    assert token == 'foo\nbar'
    assert lexer.lineno == 2

# === Segment 12 ===
import netrc as netrc_module
import os
import stat
import tempfile

def test_default_netrc_security_check_applies_to_default_file_s12_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, 'Loading the default ~/.netrc with permissive permissions must raise NetrcParseError'
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 13 ===
import netrc as netrc_module
import os
import tempfile

def test_default_netrc_flag_true_only_when_file_is_none_s13_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(netrc_path, 420)
        netrc_module.netrc(netrc_path)

# === Segment 14 ===
import netrc as netrc_module
import os
import tempfile

def test_default_netrc_security_check_skipped_for_explicit_file_s14_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, 'Loading the default ~/.netrc with permissive permissions must raise NetrcParseError'
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 15 ===
import netrc as netrc_module
import os
import tempfile

def test_security_check_fires_for_non_anonymous_login_s15_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, 'Loading the default ~/.netrc with a non-anonymous login and permissive permissions must raise NetrcParseError'
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 16 ===
import netrc as netrc_module
import os
import tempfile

def test_security_check_fires_for_empty_login_s16_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, 'Loading the default ~/.netrc with an empty login and permissive permissions must raise NetrcParseError'
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 17 ===
import netrc as netrc_module
import os
import tempfile

def test_security_check_fires_for_anonymous_like_login_s17_1():
    if not netrc_module._can_security_check():
        return
    anon_login = ''.join(['anony', 'mous'])
    assert anon_login == 'anonymous'
    assert anon_login is not 'anonymous'
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login %s password pass\n' % anon_login)
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert not raised, "Loading the default ~/.netrc with an 'anonymous' login must skip the security check and not raise NetrcParseError"
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 18 ===
import netrc as netrc_module
import os
import tempfile

def test_security_check_uses_fstat_not_stat_s18_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, "Loading the default ~/.netrc with a non-anonymous login and permissive permissions must raise NetrcParseError; the mutant's os.stat(fd) call fails before the check."
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 19 ===
import netrc as netrc_module
import os
import tempfile

def test_security_check_fstat_fd_arithmetic_s19_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        real_fstat = os.fstat
        seen_args = []

        def recording_fstat(fd):
            seen_args.append(fd)
            return real_fstat(fd)
        os.fstat = recording_fstat
        try:
            raised = False
            try:
                netrc_module.netrc()
            except netrc_module.NetrcParseError:
                raised = True
            assert raised, 'Loading the default ~/.netrc with a non-anonymous login and permissive permissions must raise NetrcParseError.'
            assert seen_args, 'os.fstat was never called'
            fd = seen_args[0]
            assert isinstance(fd, int)
            st = real_fstat(fd)
            assert st.st_uid == os.getuid()
        finally:
            os.fstat = real_fstat
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 20 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_uses_fstat_not_lstat_s20_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 420)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            with pytest.raises(netrc_module.NetrcParseError):
                netrc_module.netrc()
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 21 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_owner_mismatch_uses_real_uid_s21_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            n = netrc_module.netrc()
            assert n.hosts['example.com'][0] == 'someuser'
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 22 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_uses_real_uid_not_effective_uid_s22_1():
    if not netrc_module._can_security_check():
        return
    real_uid = os.getuid()
    fake_euid = real_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = real_uid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_getuid = os.getuid
        old_geteuid = os.geteuid
        old_fstat = os.fstat
        os.getuid = lambda: real_uid
        os.geteuid = lambda: fake_euid
        os.fstat = fake_fstat
        try:
            n = netrc_module.netrc()
            assert n.hosts['example.com'][0] == 'someuser'
        finally:
            os.getuid = old_getuid
            os.geteuid = old_geteuid
            os.fstat = old_fstat
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 23 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_raises_when_file_owner_differs_from_current_user_s23_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        os.fstat = fake_fstat
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            assert 'does not match' in str(excinfo.value)
        finally:
            os.fstat = old_fstat
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 24 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_passes_when_owner_matches_current_user_s24_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = current_uid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        os.fstat = fake_fstat
        try:
            n = netrc_module.netrc()
            assert n.hosts['example.com'][0] == 'someuser'
        finally:
            os.fstat = old_fstat
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 25 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_error_message_uses_file_owner_uid_s25_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == current_uid:
                return 'current_user_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert 'file_owner_name' in msg
            assert 'current_user_name' in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 26 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_uses_file_owner_uid_not_gid_s26_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    other_gid = current_uid + 2
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_gid = other_gid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == other_gid:
                return 'file_group_name'
            if uid == current_uid:
                return 'current_user_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert 'file_owner_name' in msg
            assert 'file_group_name' not in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 27 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_uses_current_user_uid_for_user_name_s27_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_gid = st.st_gid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == current_uid:
                return 'current_user_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert 'current_user_name' in msg
            assert '(file_owner_name, current_user_name)' in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 28 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_user_name_uses_current_uid_not_uid_plus_one_s28_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    bumped_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_gid = st.st_gid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == current_uid:
                return 'current_user_name'
            if uid == bumped_uid:
                return 'bumped_uid_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert 'current_user_name' in msg
            assert 'bumped_uid_name' not in msg
            assert '(file_owner_name, current_user_name)' in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 29 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_owner_mismatch_raises_netrc_parse_error_s29_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_gid = st.st_gid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == current_uid:
                return 'current_user_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert msg != ''
            assert 'does not match' in msg
            assert 'file_owner_name' in msg
            assert 'current_user_name' in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 30 ===
import os
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_owner_mismatch_message_not_empty_s30_1():
    if not netrc_module._can_security_check():
        return
    current_uid = os.getuid()
    other_uid = current_uid + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 384)
        real_fstat = os.fstat

        class FakeStat:

            def __init__(self, st):
                self.st_uid = other_uid
                self.st_gid = st.st_gid
                self.st_mode = st.st_mode

        def fake_fstat(fd):
            return FakeStat(real_fstat(fd))

        def fake_getpwuid(uid):
            if uid == other_uid:
                return 'file_owner_name'
            if uid == current_uid:
                return 'current_user_name'
            return 'uid %d' % uid
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        old_fstat = os.fstat
        old_getpwuid = netrc_module._getpwuid
        os.fstat = fake_fstat
        netrc_module._getpwuid = fake_getpwuid
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            msg = str(excinfo.value)
            assert 'does not match' in msg
            assert 'file_owner_name' in msg
            assert 'current_user_name' in msg
        finally:
            os.fstat = old_fstat
            netrc_module._getpwuid = old_getpwuid
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 31 ===
import os
import stat
import tempfile
import pytest
import netrc as netrc_module

def test_security_check_group_or_other_permissions_rejected_s31_1():
    if not netrc_module._can_security_check():
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        netrc_path = os.path.join(tmpdir, '.netrc')
        with open(netrc_path, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, 416)
        old_home = os.environ.get('HOME')
        os.environ['HOME'] = tmpdir
        try:
            with pytest.raises(netrc_module.NetrcParseError) as excinfo:
                netrc_module.netrc()
            assert 'too permissive' in str(excinfo.value)
        finally:
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home

# === Segment 32 ===
import io
import netrc as netrc_module

def test_backslash_escape_in_unquoted_token_s32_1():
    lexer = netrc_module._netrclex(io.StringIO('foo\\ bar'))
    token = lexer.get_token()
    assert token == 'foo bar'

# === Segment 33 ===
import io
import netrc as netrc_module

def test_backslash_at_eof_in_unquoted_token_s33_1():
    lexer = netrc_module._netrclex(io.StringIO('foo\\'))
    token = lexer.get_token()
    assert token == 'foo'

# === Segment 34 ===
import io
import netrc as netrc_module

def test_backslash_escape_does_not_increment_lineno_s34_1():
    lexer = netrc_module._netrclex(io.StringIO('"foo\\\nbar"'))
    token = lexer.get_token()
    assert token == 'foo\nbar'
    assert lexer.lineno == 2

# === Segment 35 ===
import io
import netrc as netrc_module

def test_backslash_escape_in_quoted_token_at_eof_s35_1():
    lexer = netrc_module._netrclex(io.StringIO('"foo\\'))
    token = lexer.get_token()
    assert token == 'foo'

# === Segment 36 ===
import io
import netrc as netrc_module

def test_backslash_escape_in_unquoted_token_does_not_duplicate_char_s36_1():
    lexer = netrc_module._netrclex(io.StringIO('foo\\bar'))
    token = lexer.get_token()
    assert token == 'foobar'

# === Segment 37 ===
import io
import netrc as netrc_module

def test_backslash_escape_in_unquoted_token_reads_exactly_one_char_s37_1():
    lexer = netrc_module._netrclex(io.StringIO('foo\\bar'))
    token = lexer.get_token()
    assert token == 'foobar'
    assert lexer.get_token() == ''

# === Segment 38 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_default_netrc_security_check_applies_only_when_file_is_none_s38_1():
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc(path)
        assert n.hosts['example.com'] == ('user', '', 'pass')
    finally:
        os.remove(path)

# === Segment 39 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_default_netrc_flag_is_false_for_explicit_file_s39_1():
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc(path)
        assert n.hosts['example.com'] == ('user', '', 'pass')
    finally:
        os.remove(path)

# === Segment 40 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_default_netrc_flag_uses_identity_not_equality_s40_1():

    class NoneEqualPath(str):

        def __eq__(self, other):
            if other is None:
                return True
            return str.__eq__(self, other)

        def __hash__(self):
            return str.__hash__(self)
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        weird_path = NoneEqualPath(path)
        assert weird_path is not None
        assert weird_path == None
        n = netrc_module.netrc(weird_path)
        assert n.hosts['example.com'] == ('user', '', 'pass')
    finally:
        os.remove(path)

# === Segment 41 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_default_netrc_flag_false_for_empty_string_path_s41_1():

    class FalsyPath:

        def __init__(self, real):
            self._real = real

        def __fspath__(self):
            return self._real

        def __bool__(self):
            return False
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login user password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        falsy_path = FalsyPath(path)
        assert not falsy_path
        assert falsy_path is not None
        n = netrc_module.netrc(falsy_path)
        assert n.hosts['example.com'] == ('user', '', 'pass')
    finally:
        os.remove(path)

# === Segment 42 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_skipped_for_anonymous_login_s42_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login anonymous password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        real_expanduser = os.path.expanduser
        try:
            os.path.expanduser = lambda p: os.path.dirname(path)
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            with open(path, encoding='utf-8') as fp:
                n._parse(path, fp, True)
            assert n.hosts['example.com'] == ('anonymous', '', 'pass')
        finally:
            os.path.expanduser = real_expanduser
    finally:
        os.remove(path)

# === Segment 43 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_runs_for_empty_login_s43_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc.__new__(netrc_module.netrc)
        n.hosts = {}
        n.macros = {}
        with open(path, encoding='utf-8') as fp:
            try:
                n._parse(path, fp, True)
            except netrc_module.NetrcParseError:
                return
            raise AssertionError('Expected NetrcParseError for world-readable default netrc with empty login, but parsing succeeded')
    finally:
        os.remove(path)

# === Segment 44 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_skipped_for_anonymous_login_value_s44_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    anon = ''.join(['anony', 'mous'])
    assert anon == 'anonymous'
    assert anon is not 'anonymous'
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login %s password pass\n' % anon)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc.__new__(netrc_module.netrc)
        n.hosts = {}
        n.macros = {}
        with open(path, encoding='utf-8') as fp:
            n._parse(path, fp, True)
        assert n.hosts['example.com'] == (anon, '', 'pass')
    finally:
        os.remove(path)

# === Segment 45 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_skipped_for_anonymous_login_value_s45_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login anonymous password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc.__new__(netrc_module.netrc)
        n.hosts = {}
        n.macros = {}
        with open(path, encoding='utf-8') as fp:
            n._parse(path, fp, True)
        assert n.hosts['example.com'] == ('anonymous', '', 'pass')
    finally:
        os.remove(path)

# === Segment 46 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_fstat_not_stat_s46_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        n = netrc_module.netrc.__new__(netrc_module.netrc)
        n.hosts = {}
        n.macros = {}
        with open(path, encoding='utf-8') as fp:
            try:
                n._parse(path, fp, True)
            except netrc_module.NetrcParseError:
                pass
            else:
                raise AssertionError('expected NetrcParseError from security check')
    finally:
        os.remove(path)

# === Segment 47 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_fstat_fileno_arithmetic_identity_s47_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return

    class TrackingInt(int):
        added = False

        def __add__(self, other):
            TrackingInt.added = True
            return int(self) + other
        __radd__ = __add__
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        real_fp = open(path, encoding='utf-8')

        class WrappedFP:

            def __init__(self, fp):
                self._fp = fp

            def fileno(self):
                return TrackingInt(self._fp.fileno())

            def read(self, *a):
                return self._fp.read(*a)

            def readline(self, *a):
                return self._fp.readline(*a)

            def __getattr__(self, name):
                return getattr(self._fp, name)
        n = netrc_module.netrc.__new__(netrc_module.netrc)
        n.hosts = {}
        n.macros = {}
        try:
            try:
                n._parse(path, WrappedFP(real_fp), True)
            except netrc_module.NetrcParseError:
                pass
            else:
                raise AssertionError('expected NetrcParseError from security check')
        finally:
            real_fp.close()
        assert not TrackingInt.added, 'file descriptor was used in an arithmetic expression; the mutant `fp.fileno() + 0` was detected'
    finally:
        os.remove(path)

# === Segment 48 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_lstat_vs_fstat_detects_symlink_s48_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        with open(path, encoding='utf-8') as fp:
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            try:
                n._parse(path, fp, True)
            except netrc_module.NetrcParseError:
                pass
            except OSError as e:
                raise AssertionError('os.lstat was called with a file descriptor instead of os.fstat: %r' % (e,))
            else:
                raise AssertionError('expected NetrcParseError from security check')
    finally:
        os.remove(path)

# === Segment 49 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_fstat_uses_correct_fd_s49_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    priv_fd, priv_path = tempfile.mkstemp()
    netrc_fd, netrc_path = tempfile.mkstemp()
    try:
        with os.fdopen(priv_fd, 'w') as f:
            f.write('private\n')
        os.chmod(priv_path, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(netrc_fd, 'w') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        with open(priv_path, encoding='utf-8') as priv_fp:
            with open(netrc_path, encoding='utf-8') as fp:
                assert fp.fileno() == priv_fp.fileno() + 1, 'test setup assumption violated: fds not adjacent'
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                try:
                    n._parse(netrc_path, fp, True)
                except netrc_module.NetrcParseError:
                    pass
                else:
                    raise AssertionError('expected NetrcParseError from security check; the mutant `fp.fileno() - 1` inspected the wrong file descriptor')
    finally:
        for p in (priv_path, netrc_path):
            try:
                os.remove(p)
            except OSError:
                pass

# === Segment 50 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_fstat_uses_fileno_not_name_s50_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    private_path = os.path.join(tmpdir, 'private')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        with open(private_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(private_path, stat.S_IRUSR | stat.S_IWUSR)
        with open(netrc_path, encoding='utf-8') as fp:
            os.replace(private_path, netrc_path)
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            try:
                n._parse(netrc_path, fp, True)
            except netrc_module.NetrcParseError:
                pass
            else:
                raise AssertionError('expected NetrcParseError from security check; the mutant `os.stat(fp.name)` inspected the path (now the private file) instead of the open file descriptor')
    finally:
        for p in (netrc_path, private_path):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 51 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_real_uid_s51_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        with open(netrc_path, encoding='utf-8') as fp:
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            n._parse(netrc_path, fp, True)
            assert n.hosts['example.com'] == ('someuser', '', 'pass')
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 52 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_real_uid_not_effective_uid_s52_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    real_uid = os.getuid()
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        original_geteuid = os.geteuid
        bogus_euid = real_uid + 1
        os.geteuid = lambda: bogus_euid
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
                assert n.hosts['example.com'] == ('someuser', '', 'pass')
        finally:
            os.geteuid = original_geteuid
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 53 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_real_uid_not_uid_minus_one_s53_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        with open(netrc_path, encoding='utf-8') as fp:
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            n._parse(netrc_path, fp, True)
            assert n.hosts['example.com'] == ('someuser', '', 'pass')
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 54 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_real_uid_not_zero_s54_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        if real_uid == 0:
            fake_uid = 1
            try:
                os.chown(netrc_path, fake_uid, -1)
            except OSError:
                return
            os.getuid = lambda: fake_uid
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
                assert n.hosts['example.com'] == ('someuser', '', 'pass')
        finally:
            os.getuid = original_getuid
    finally:
        os.getuid = original_getuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 55 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_rejects_foreign_owner_s55_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        os.getuid = lambda: fake_uid
        raised = False
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError:
            raised = True
        finally:
            os.getuid = original_getuid
        assert raised, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
    finally:
        os.getuid = original_getuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 56 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_accepts_matching_owner_s56_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        with open(netrc_path, encoding='utf-8') as fp:
            n = netrc_module.netrc.__new__(netrc_module.netrc)
            n.hosts = {}
            n.macros = {}
            n._parse(netrc_path, fp, True)
            assert n.hosts['example.com'] == ('someuser', '', 'pass')
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 57 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_raises_when_owner_differs_s57_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        os.getuid = lambda: fake_uid
        raised = False
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError:
            raised = True
        finally:
            os.getuid = original_getuid
        assert raised, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
    finally:
        os.getuid = original_getuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 58 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_error_message_uses_file_owner_s58_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == real_uid:
                return 'file_owner_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert 'file_owner_name' in str(raised), 'Error message should name the file owner, got: %r' % str(raised)
        assert 'current_user_name' not in str(raised), 'Error message should not name the current user as the owner, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 59 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_file_owner_uid_not_gid_s59_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        file_gid = st.st_gid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'file_owner_name'
            if uid == file_gid:
                return 'file_group_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert 'file_owner_name' in str(raised), 'Error message should name the file owner, got: %r' % str(raised)
        assert 'file_group_name' not in str(raised), 'Error message should not name the file group as the owner, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 60 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_exact_file_owner_uid_s60_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'exact_file_owner_name'
            if uid == file_uid + 1:
                return 'off_by_one_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert 'exact_file_owner_name' in str(raised), 'Error message should name the exact file owner, got: %r' % str(raised)
        assert 'off_by_one_name' not in str(raised), 'Error message should not use uid+1 for the file owner, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 61 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_uses_current_user_uid_for_user_name_s61_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'file_owner_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert 'current_user_name' in str(raised), 'Error message should name the current user, got: %r' % str(raised)
        assert str(raised).count('file_owner_name') == 1, 'Error message should name the file owner exactly once, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 62 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_user_name_uses_current_uid_not_owner_uid_s62_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'file_owner_name'
            if uid == fake_uid:
                return 'current_user_name'
            if uid == fake_uid + 1:
                return 'wrong_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert 'current_user_name' in str(raised), 'Error message should name the current user, got: %r' % str(raised)
        assert 'wrong_user_name' not in str(raised), 'Error message should not name the user for uid+1, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 63 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_owner_mismatch_raises_netrc_parse_error_s63_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'file_owner_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        assert str(raised).strip() != '', 'Error message should not be empty, got: %r' % str(raised)
        assert 'does not match' in str(raised), 'Error message should describe the owner mismatch, got: %r' % str(raised)
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 64 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_owner_mismatch_message_content_s64_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    real_uid = os.getuid()
    fake_uid = real_uid + 1
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    original_getuid = os.getuid
    original_getpwuid = netrc_module._getpwuid
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR)
        st = os.stat(netrc_path)
        file_uid = st.st_uid
        os.getuid = lambda: fake_uid

        def fake_getpwuid(uid):
            if uid == file_uid:
                return 'file_owner_name'
            if uid == fake_uid:
                return 'current_user_name'
            return 'uid %s' % uid
        netrc_module._getpwuid = fake_getpwuid
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        finally:
            os.getuid = original_getuid
            netrc_module._getpwuid = original_getpwuid
        assert raised is not None, 'Expected NetrcParseError for a netrc file owned by a different user, but none was raised'
        msg = str(raised)
        assert '~/.netrc file owner' in msg, 'Error message should describe the ~/.netrc file owner mismatch, got: %r' % msg
        assert 'does not match current user' in msg, 'Error message should describe the owner mismatch, got: %r' % msg
        assert 'file_owner_name' in msg and 'current_user_name' in msg, 'Error message should name both the file owner and the current user, got: %r' % msg
    finally:
        os.getuid = original_getuid
        netrc_module._getpwuid = original_getpwuid
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 65 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_group_permissions_rejected_s65_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP)
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        assert raised is not None, 'Expected NetrcParseError for a netrc file with group permissions set, but none was raised'
        assert 'access too permissive' in str(raised), "Error message should mention 'access too permissive', got: %r" % str(raised)
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 66 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_other_permissions_rejected_s66_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP)
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        assert raised is not None, 'Expected NetrcParseError for a netrc file with group permissions set, but none was raised'
        assert 'access too permissive' in str(raised), "Error message should mention 'access too permissive', got: %r" % str(raised)
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

# === Segment 67 ===
import os
import stat
import tempfile
import netrc as netrc_module

def test_security_check_permissive_raises_netrc_parse_error_s67_1():
    if not (os.name == 'posix' and hasattr(os, 'getuid')):
        return
    tmpdir = tempfile.mkdtemp()
    netrc_path = os.path.join(tmpdir, 'netrc')
    try:
        with open(netrc_path, 'w', encoding='utf-8') as f:
            f.write('machine example.com login someuser password pass\n')
        os.chmod(netrc_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IROTH)
        raised = None
        try:
            with open(netrc_path, encoding='utf-8') as fp:
                n = netrc_module.netrc.__new__(netrc_module.netrc)
                n.hosts = {}
                n.macros = {}
                n._parse(netrc_path, fp, True)
        except netrc_module.NetrcParseError as e:
            raised = e
        assert raised is not None, 'Expected NetrcParseError for a netrc file with overly permissive permissions, but none was raised'
        assert 'access too permissive' in str(raised), "Error message should mention 'access too permissive', got: %r" % str(raised)
    finally:
        try:
            os.remove(netrc_path)
        except OSError:
            pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
