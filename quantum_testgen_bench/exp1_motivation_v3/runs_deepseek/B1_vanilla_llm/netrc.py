import io
import os
import stat
import sys
import tempfile
import pytest

import netrc
from netrc import netrc as NetrcClass, NetrcParseError, _netrclex


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_netrc(tmp_path, content, name=".netrc"):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return str(p)


def make_netrc(tmp_path, content):
    return NetrcClass(write_netrc(tmp_path, content))


# ---------------------------------------------------------------------------
# NetrcParseError
# ---------------------------------------------------------------------------

def test_parse_error_attributes():
    err = NetrcParseError("boom", "file.txt", 42)
    assert err.msg == "boom"
    assert err.filename == "file.txt"
    assert err.lineno == 42
    assert str(err) == "boom (file.txt, line 42)"


def test_parse_error_defaults():
    err = NetrcParseError("oops")
    assert err.filename is None
    assert err.lineno is None
    assert str(err) == "oops (None, line None)"


def test_parse_error_is_exception():
    assert issubclass(NetrcParseError, Exception)


# ---------------------------------------------------------------------------
# _netrclex
# ---------------------------------------------------------------------------

def test_lexer_simple_tokens():
    lex = _netrclex(io.StringIO("machine example.com login bob"))
    assert lex.get_token() == "machine"
    assert lex.get_token() == "example.com"
    assert lex.get_token() == "login"
    assert lex.get_token() == "bob"
    assert lex.get_token() == ""


def test_lexer_quoted_token():
    lex = _netrclex(io.StringIO('"hello world"'))
    assert lex.get_token() == "hello world"


def test_lexer_quoted_with_escape():
    lex = _netrclex(io.StringIO('"a\\"b"'))
    assert lex.get_token() == 'a"b'


def test_lexer_backslash_escape():
    lex = _netrclex(io.StringIO("a\\ b"))
    assert lex.get_token() == "a b"


def test_lexer_pushback():
    lex = _netrclex(io.StringIO("one two"))
    t = lex.get_token()
    assert t == "one"
    lex.push_token(t)
    assert lex.get_token() == "one"
    assert lex.get_token() == "two"


def test_lexer_lineno_tracking():
    lex = _netrclex(io.StringIO("a\nb\nc"))
    assert lex.lineno == 1
    lex.get_token()
    assert lex.lineno == 2
    lex.get_token()
    assert lex.lineno == 3


def test_lexer_empty_input():
    lex = _netrclex(io.StringIO(""))
    assert lex.get_token() == ""


# ---------------------------------------------------------------------------
# netrc parsing
# ---------------------------------------------------------------------------

def test_basic_machine(tmp_path):
    n = make_netrc(tmp_path, "machine example.com login bob password secret\n")
    assert n.hosts["example.com"] == ("bob", "", "secret")
    assert n.authenticators("example.com") == ("bob", "", "secret")


def test_user_alias_for_login(tmp_path):
    n = make_netrc(tmp_path, "machine example.com user bob password secret\n")
    assert n.hosts["example.com"] == ("bob", "", "secret")


def test_account_field(tmp_path):
    n = make_netrc(
        tmp_path,
        "machine example.com login bob account acct password secret\n",
    )
    assert n.hosts["example.com"] == ("bob", "acct", "secret")


def test_default_entry(tmp_path):
    n = make_netrc(tmp_path, "default login anon password guest\n")
    assert n.hosts["default"] == ("anon", "", "guest")
    assert n.authenticators("unknown.host") == ("anon", "", "guest")


def test_authenticators_missing(tmp_path):
    n = make_netrc(tmp_path, "machine example.com login bob password secret\n")
    assert n.authenticators("nope") is None


def test_multiple_machines(tmp_path):
    content = (
        "machine a.com login u1 password p1\n"
        "machine b.com login u2 password p2\n"
    )
    n = make_netrc(tmp_path, content)
    assert n.hosts["a.com"] == ("u1", "", "p1")
    assert n.hosts["b.com"] == ("u2", "", "p2")


def test_comments_ignored(tmp_path):
    content = (
        "# a comment line\n"
        "machine example.com login bob password secret # trailing\n"
    )
    n = make_netrc(tmp_path, content)
    assert n.hosts["example.com"] == ("bob", "", "secret")


def test_quoted_values(tmp_path):
    content = 'machine example.com login "bob smith" password "p w"\n'
    n = make_netrc(tmp_path, content)
    assert n.hosts["example.com"] == ("bob smith", "", "p w")


def test_macdef(tmp_path):
    content = (
        "macdef init\n"
        "cd /tmp\n"
        "ls\n"
        "\n"
        "machine example.com login bob password secret\n"
    )
    n = make_netrc(tmp_path, content)
    assert n.macros["init"] == ["cd /tmp\n", "ls\n"]
    assert n.hosts["example.com"] == ("bob", "", "secret")


def test_macdef_missing_terminator(tmp_path):
    content = "macdef init\ncd /tmp\n"
    with pytest.raises(NetrcParseError):
        make_netrc(tmp_path, content)


def test_bad_toplevel_token(tmp_path):
    with pytest.raises(NetrcParseError):
        make_netrc(tmp_path, "bogus foo\n")


def test_missing_machine_name(tmp_path):
    with pytest.raises(NetrcParseError):
        make_netrc(tmp_path, "machine\n")


def test_bad_follower_token(tmp_path):
    with pytest.raises(NetrcParseError):
        make_netrc(tmp_path, "machine example.com bogus value\n")


def test_empty_file(tmp_path):
    n = make_netrc(tmp_path, "")
    assert n.hosts == {}
    assert n.macros == {}


def test_whitespace_only_file(tmp_path):
    n = make_netrc(tmp_path, "   \n\t\n")
    assert n.hosts == {}


def test_utf8_content(tmp_path):
    content = "machine example.com login b\u00f6b password s\u00e9cret\n"
    n = make_netrc(tmp_path, content)
    assert n.hosts["example.com"] == ("b\u00f6b", "", "s\u00e9cret")


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

def test_repr_roundtrip(tmp_path):
    content = "machine example.com login bob password secret\n"
    n = make_netrc(tmp_path, content)
    rep = repr(n)
    assert "machine example.com" in rep
    assert "login bob" in rep
    assert "password secret" in rep


def test_repr_includes_account(tmp_path):
    content = "machine example.com login bob account acct password secret\n"
    n = make_netrc(tmp_path, content)
    rep = repr(n)
    assert "account acct" in rep


def test_repr_includes_macros(tmp_path):
    content = "macdef init\ncd /tmp\n\n"
    n = make_netrc(tmp_path, content)
    rep = repr(n)
    assert "macdef init" in rep
    assert "cd /tmp" in rep


def test_repr_empty(tmp_path):
    n = make_netrc(tmp_path, "")
    assert repr(n) == ""


# ---------------------------------------------------------------------------
# default file location
# ---------------------------------------------------------------------------

def test_default_file_uses_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".netrc").write_text(
        "machine example.com login bob password secret\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda p: str(home) if p == "~" else p)
    n = NetrcClass()
    assert n.hosts["example.com"] == ("bob", "", "secret")


# ---------------------------------------------------------------------------
# security check
# ---------------------------------------------------------------------------

def test_security_check_skipped_for_explicit_file(tmp_path):
    # Explicit file should not trigger security checks even if permissive.
    p = tmp_path / ".netrc"
    p.write_text("machine example.com login bob password secret\n",
                 encoding="utf-8")
    os.chmod(p, 0o666)
    n = NetrcClass(str(p))
    assert n.hosts["example.com"] == ("bob", "", "secret")


def test_security_check_anonymous_skipped(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    p = home / ".netrc"
    p.write_text("machine example.com login anonymous password x\n",
                 encoding="utf-8")
    os.chmod(p, 0o666)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda x: str(home) if x == "~" else x)
    n = NetrcClass()
    assert n.hosts["example.com"] == ("anonymous", "", "x")


@pytest.mark.skipif(not netrc._can_security_check(),
                    reason="security check not available")
def test_security_check_permissive_raises(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    p = home / ".netrc"
    p.write_text("machine example.com login bob password secret\n",
                 encoding="utf-8")
    os.chmod(p, 0o666)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda x: str(home) if x == "~" else x)
    with pytest.raises(NetrcParseError):
        NetrcClass()


@pytest.mark.skipif(not netrc._can_security_check(),
                    reason="security check not available")
def test_security_check_owner_mismatch_raises(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    p = home / ".netrc"
    p.write_text("machine example.com login bob password secret\n",
                 encoding="utf-8")
    os.chmod(p, 0o600)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(os.path, "expanduser",
                        lambda x: str(home) if x == "~" else x)
    real_fstat = os.fstat

    def fake_fstat(fd):
        st = real_fstat(fd)
        return os.stat_result((
            st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
            st.st_uid + 1, st.st_gid, st.st_size,
            st.st_atime, st.st_mtime, st.st_ctime,
        ))

    monkeypatch.setattr(os, "fstat", fake_fstat)
    with pytest.raises(NetrcParseError):
        NetrcClass()


# ---------------------------------------------------------------------------
# _getpwuid
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not hasattr(os, "getuid"),
                    reason="os.getuid not available on this platform")
def test_getpwuid_returns_string():
    result = netrc._getpwuid(os.getuid())
    assert isinstance(result, str)


def test_getpwuid_unknown_uid():
    # Very large uid unlikely to exist.
    result = netrc._getpwuid(2 ** 31 - 1)
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _can_security_check
# ---------------------------------------------------------------------------

def test_can_security_check_returns_bool():
    assert isinstance(netrc._can_security_check(), bool)


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

def test_all_exports():
    assert "netrc" in netrc.__all__
    assert "NetrcParseError" in netrc.__all__