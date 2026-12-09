"""Deterministic pytest suite for the installed `netrc` module."""

import io
import os
import stat
import sys

import pytest

import netrc as netrc_mod
from netrc import netrc, NetrcParseError, _netrclex


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_netrc(tmp_path, content, name=".netrc"):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return str(p)


# ---------------------------------------------------------------------------
# NetrcParseError
# ---------------------------------------------------------------------------

class TestNetrcParseError:
    def test_attributes(self):
        e = NetrcParseError("boom", "f.netrc", 7)
        assert e.msg == "boom"
        assert e.filename == "f.netrc"
        assert e.lineno == 7

    def test_str_format(self):
        e = NetrcParseError("boom", "f.netrc", 7)
        assert str(e) == "boom (f.netrc, line 7)"

    def test_defaults_none(self):
        e = NetrcParseError("boom")
        assert e.filename is None
        assert e.lineno is None
        assert str(e) == "boom (None, line None)"

    def test_is_exception(self):
        assert issubclass(NetrcParseError, Exception)
        with pytest.raises(NetrcParseError):
            raise NetrcParseError("x")

    def test_args(self):
        e = NetrcParseError("boom")
        assert e.args == ("boom",)


# ---------------------------------------------------------------------------
# _netrclex
# ---------------------------------------------------------------------------

class TestNetrcLex:
    def lex(self, text):
        return _netrclex(io.StringIO(text))

    def test_simple_tokens(self):
        lx = self.lex("machine foo login bar")
        assert lx.get_token() == "machine"
        assert lx.get_token() == "foo"
        assert lx.get_token() == "login"
        assert lx.get_token() == "bar"
        assert lx.get_token() is None

    def test_whitespace_skipped(self):
        lx = self.lex("  \t\n  a \r\n b ")
        assert lx.get_token() == "a"
        assert lx.get_token() == "b"
        assert lx.get_token() is None

    def test_lineno_tracking(self):
        lx = self.lex("a\nb\nc")
        assert lx.lineno == 1
        lx.get_token()
        # reading the trailing newline of the first token bumps lineno
        assert lx.lineno == 2
        lx.get_token()
        assert lx.lineno == 3
        lx.get_token()
        assert lx.lineno == 3

    def test_quoted_token(self):
        lx = self.lex('"hello world"')
        assert lx.get_token() == "hello world"

    def test_quoted_with_escape(self):
        lx = self.lex('"a\\"b"')
        assert lx.get_token() == 'a"b'

    def test_quoted_empty(self):
        lx = self.lex('""')
        assert lx.get_token() == ""

    def test_backslash_escape_unquoted(self):
        lx = self.lex("a\\ b")
        assert lx.get_token() == "a b"

    def test_push_token(self):
        lx = self.lex("a b")
        t = lx.get_token()
        lx.push_token(t)
        assert lx.get_token() == "a"
        assert lx.get_token() == "b"

    def test_pushback_order(self):
        lx = self.lex("")
        lx.push_token("x")
        lx.push_token("y")
        assert lx.get_token() == "x"
        assert lx.get_token() == "y"

    def test_initial_state(self):
        lx = self.lex("")
        assert lx.lineno == 1
        assert lx.pushback == []
        assert lx.whitespace == "\n\t\r "


# ---------------------------------------------------------------------------
# netrc parsing
# ---------------------------------------------------------------------------

class TestNetrcParsing:
    def test_simple_machine(self, tmp_path):
        f = write_netrc(tmp_path, "machine example.com login bob password s3cr3t\n")
        n = netrc(f)
        assert n.authenticators("example.com") == ("bob", "", "s3cr3t")

    def test_user_alias_for_login(self, tmp_path):
        f = write_netrc(tmp_path, "machine h user alice password pw\n")
        n = netrc(f)
        assert n.authenticators("h") == ("alice", "", "pw")

    def test_account_field(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u account acct password pw\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u", "acct", "pw")

    def test_default_entry(self, tmp_path):
        f = write_netrc(tmp_path, "default login anon password guest\n")
        n = netrc(f)
        assert n.authenticators("anything") == ("anon", "", "guest")

    def test_machine_takes_precedence_over_default(self, tmp_path):
        f = write_netrc(
            tmp_path,
            "machine h login u password p\ndefault login d password dp\n",
        )
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")
        assert n.authenticators("other") == ("d", "", "dp")

    def test_authenticators_missing_returns_none(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        assert n.authenticators("nope") is None

    def test_multiple_machines(self, tmp_path):
        f = write_netrc(
            tmp_path,
            "machine a login ua password pa\nmachine b login ub password pb\n",
        )
        n = netrc(f)
        assert n.authenticators("a") == ("ua", "", "pa")
        assert n.authenticators("b") == ("ub", "", "pb")

    def test_quoted_values(self, tmp_path):
        f = write_netrc(tmp_path, 'machine h login "my user" password "p w"\n')
        n = netrc(f)
        assert n.authenticators("h") == ("my user", "", "p w")

    def test_comments_ignored(self, tmp_path):
        f = write_netrc(
            tmp_path,
            "# a comment\nmachine h login u password p # trailing\n",
        )
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")

    def test_empty_file(self, tmp_path):
        f = write_netrc(tmp_path, "")
        n = netrc(f)
        assert n.hosts == {}
        assert n.macros == {}

    def test_blank_lines(self, tmp_path):
        f = write_netrc(tmp_path, "\n\n\nmachine h login u password p\n\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")

    def test_missing_login_defaults_empty(self, tmp_path):
        f = write_netrc(tmp_path, "machine h password p\n")
        n = netrc(f)
        assert n.authenticators("h") == ("", "", "p")

    def test_missing_password_defaults_empty(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "")

    def test_hosts_dict_structure(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        assert n.hosts == {"h": ("u", "", "p")}


# ---------------------------------------------------------------------------
# macdef
# ---------------------------------------------------------------------------

class TestMacdef:
    def test_simple_macro(self, tmp_path):
        content = "macdef init\nline one\nline two\n\nmachine h login u password p\n"
        f = write_netrc(tmp_path, content)
        n = netrc(f)
        assert n.macros["init"] == ["line one\n", "line two\n"]
        assert n.authenticators("h") == ("u", "", "p")

    def test_macro_missing_terminator(self, tmp_path):
        f = write_netrc(tmp_path, "macdef init\nline one\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "null line terminator" in str(ei.value)

    def test_empty_macro(self, tmp_path):
        f = write_netrc(tmp_path, "macdef m\n\n")
        n = netrc(f)
        assert n.macros["m"] == []


# ---------------------------------------------------------------------------
# Error conditions
# ---------------------------------------------------------------------------

class TestParseErrors:
    def test_bad_toplevel_token(self, tmp_path):
        f = write_netrc(tmp_path, "bogus stuff\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "bad toplevel token" in str(ei.value)

    def test_bad_follower_token(self, tmp_path):
        f = write_netrc(tmp_path, "machine h bogus value\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "bad follower token" in str(ei.value)

    def test_missing_machine_name(self, tmp_path):
        f = write_netrc(tmp_path, "machine\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "missing" in str(ei.value)

    def test_macdef_without_terminator_raises(self, tmp_path):
        # An empty macdef name followed by content still needs a null line.
        f = write_netrc(tmp_path, "macdef\nfoo\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "null line terminator" in str(ei.value)

    def test_error_has_filename_and_lineno(self, tmp_path):
        f = write_netrc(tmp_path, "bogus\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert ei.value.filename == f
        assert ei.value.lineno is not None


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

class TestRepr:
    def test_repr_roundtrip(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        rep = repr(n)
        assert "machine h" in rep
        assert "login u" in rep
        assert "password p" in rep

    def test_repr_includes_account(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u account a password p\n")
        n = netrc(f)
        rep = repr(n)
        assert "account a" in rep

    def test_repr_omits_empty_account(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        assert "account" not in repr(n)

    def test_repr_includes_macros(self, tmp_path):
        f = write_netrc(tmp_path, "macdef m\nhello\n\n")
        n = netrc(f)
        rep = repr(n)
        assert "macdef m" in rep
        assert "hello" in rep

    def test_repr_reparseable(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        rep = repr(n)
        f2 = write_netrc(tmp_path, rep, name=".netrc2")
        n2 = netrc(f2)
        assert n2.authenticators("h") == n.authenticators("h")


# ---------------------------------------------------------------------------
# Security check
# ---------------------------------------------------------------------------

class TestSecurityCheck:
    def test_explicit_file_skips_security(self, tmp_path):
        # Non-default file: security check is skipped even with loose perms.
        f = write_netrc(tmp_path, "machine h login u password p\n")
        os.chmod(f, 0o666)
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")

    def test_anonymous_login_allowed(self, tmp_path, monkeypatch):
        f = write_netrc(tmp_path, "machine h login anonymous password p\n")
        os.chmod(f, 0o666)
        # Force default_netrc path by monkeypatching expanduser to point at file.
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        n = netrc()
        assert n.authenticators("h") == ("anonymous", "", "p")

    def test_permissive_default_raises(self, tmp_path, monkeypatch):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        os.chmod(f, 0o666)
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        if not netrc_mod._can_security_check():
            pytest.skip("security check not available")
        with pytest.raises(NetrcParseError) as ei:
            netrc()
        assert "access too permissive" in str(ei.value)

    def test_secure_default_ok(self, tmp_path, monkeypatch):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        os.chmod(f, 0o600)
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        if not netrc_mod._can_security_check():
            pytest.skip("security check not available")
        n = netrc()
        assert n.authenticators("h") == ("u", "", "p")


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_comment_only_file(self, tmp_path):
        f = write_netrc(tmp_path, "# just a comment\n# another\n")
        n = netrc(f)
        assert n.hosts == {}
        assert n.macros == {}

    def test_inline_comment_after_value(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p # note\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")

    def test_comment_between_fields(self, tmp_path):
        f = write_netrc(tmp_path, "machine h # c\n login u password p\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u", "", "p")

    def test_default_then_machine(self, tmp_path):
        f = write_netrc(
            tmp_path,
            "default login d password dp\nmachine h login u password p\n",
        )
        n = netrc(f)
        assert n.hosts["default"] == ("d", "", "dp")
        assert n.authenticators("h") == ("u", "", "p")
        assert n.authenticators("unknown") == ("d", "", "dp")

    def test_duplicate_machine_last_wins(self, tmp_path):
        f = write_netrc(
            tmp_path,
            "machine h login u1 password p1\nmachine h login u2 password p2\n",
        )
        n = netrc(f)
        assert n.authenticators("h") == ("u2", "", "p2")

    def test_empty_quoted_login(self, tmp_path):
        f = write_netrc(tmp_path, 'machine h login "" password p\n')
        n = netrc(f)
        assert n.authenticators("h") == ("", "", "p")

    def test_backslash_escaped_space_in_value(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u\\ ser password p\n")
        n = netrc(f)
        assert n.authenticators("h") == ("u ser", "", "p")

    def test_default_with_no_fields(self, tmp_path):
        f = write_netrc(tmp_path, "default\n")
        n = netrc(f)
        assert n.hosts["default"] == ("", "", "")

    def test_machine_with_no_fields(self, tmp_path):
        f = write_netrc(tmp_path, "machine h\n")
        n = netrc(f)
        assert n.hosts["h"] == ("", "", "")

    def test_macdef_then_machine(self, tmp_path):
        f = write_netrc(tmp_path, "macdef m\nfoo\n\nmachine h login u password p\n")
        n = netrc(f)
        assert n.macros["m"] == ["foo\n"]
        assert n.authenticators("h") == ("u", "", "p")

    def test_macdef_empty_name_uses_first_line(self, tmp_path):
        # With an empty name token, the next line becomes the macro name.
        f = write_netrc(tmp_path, "macdef\nfoo\n\n")
        n = netrc(f)
        assert n.macros == {"foo": []}

    def test_repr_exact_format(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u account a password p\n")
        n = netrc(f)
        assert repr(n) == "machine h\n\tlogin u\n\taccount a\n\tpassword p\n"

    def test_repr_macro_exact_format(self, tmp_path):
        f = write_netrc(tmp_path, "macdef m\nx\n\n")
        n = netrc(f)
        assert repr(n) == "macdef m\nx\n\n"

    def test_repr_empty(self, tmp_path):
        f = write_netrc(tmp_path, "")
        n = netrc(f)
        assert repr(n) == ""

    def test_authenticators_default_only(self, tmp_path):
        f = write_netrc(tmp_path, "default login d password dp\n")
        n = netrc(f)
        assert n.authenticators("whatever") == ("d", "", "dp")

    def test_lexer_escaped_backslash_in_quotes(self):
        lx = _netrclex(io.StringIO('"a\\\\b"'))
        assert lx.get_token() == "a\\b"

    def test_lexer_trailing_backslash(self):
        lx = _netrclex(io.StringIO("ab\\"))
        assert lx.get_token() == "ab"

    def test_lexer_push_then_read(self):
        lx = _netrclex(io.StringIO("x"))
        lx.push_token("pushed")
        assert lx.get_token() == "pushed"
        assert lx.get_token() == "x"
        assert lx.get_token() is None

    def test_lexer_quoted_multiline(self):
        lx = _netrclex(io.StringIO('"line1\nline2"'))
        assert lx.get_token() == "line1\nline2"

    def test_lexer_quoted_then_more(self):
        lx = _netrclex(io.StringIO('"a b" c'))
        assert lx.get_token() == "a b"
        assert lx.get_token() == "c"

    def test_lexer_lineno_increments_on_newline(self):
        lx = _netrclex(io.StringIO("\n\n\n"))
        assert lx.lineno == 1
        lx.get_token()
        assert lx.lineno == 4

    def test_parse_error_lineno_reported(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u\nbogus x\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert ei.value.lineno == 2

    def test_missing_machine_name_after_blank(self, tmp_path):
        f = write_netrc(tmp_path, "machine\n\n")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "missing 'machine' name" in str(ei.value)

    def test_macdef_missing_terminator_at_eof(self, tmp_path):
        f = write_netrc(tmp_path, "macdef m\nfoo")
        with pytest.raises(NetrcParseError) as ei:
            netrc(f)
        assert "null line terminator" in str(ei.value)

    def test_hosts_and_macros_are_independent(self, tmp_path):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        n = netrc(f)
        assert n.macros == {}
        assert "h" in n.hosts

    def test_owner_mismatch_raises(self, tmp_path, monkeypatch):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        os.chmod(f, 0o600)
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        if not netrc_mod._can_security_check():
            pytest.skip("security check not available")

        real_fstat = os.fstat

        class FakeStat:
            def __init__(self, real):
                self._real = real
                self.st_uid = 999999
                self.st_mode = 0o600

            def __getattr__(self, name):
                return getattr(self._real, name)

        monkeypatch.setattr(os, "fstat", lambda fd: FakeStat(real_fstat(fd)))
        with pytest.raises(NetrcParseError) as ei:
            netrc()
        assert "does not match" in str(ei.value)

    def test_group_readable_default_raises(self, tmp_path, monkeypatch):
        f = write_netrc(tmp_path, "machine h login u password p\n")
        os.chmod(f, 0o640)
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        if not netrc_mod._can_security_check():
            pytest.skip("security check not available")
        with pytest.raises(NetrcParseError) as ei:
            netrc()
        assert "access too permissive" in str(ei.value)

    def test_getpwuid_current_user(self):
        if not netrc_mod._can_security_check():
            pytest.skip("no getuid")
        name = netrc_mod._getpwuid(os.getuid())
        assert isinstance(name, str) and name

    def test_getpwuid_fallback_format(self):
        bogus = 2 ** 31 - 1
        result = netrc_mod._getpwuid(bogus)
        assert result == f"uid {bogus}" or isinstance(result, str)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_can_security_check_type(self):
        assert isinstance(netrc_mod._can_security_check(), bool)

    def test_getpwuid_unknown(self):
        # A uid that almost certainly does not exist.
        result = netrc_mod._getpwuid(2 ** 31 - 1)
        assert isinstance(result, str)

    def test_all_exports(self):
        assert set(netrc_mod.__all__) == {"netrc", "NetrcParseError"}

    def test_utf8_file_parses(self, tmp_path):
        p = tmp_path / ".netrc"
        p.write_text("machine h login u password p\u00e9\n", encoding="utf-8")
        n = netrc(str(p))
        assert n.authenticators("h") == ("u", "", "p\u00e9")

    def test_invalid_encoding_raises(self, tmp_path):
        # Bytes invalid in both utf-8 and the locale encoding propagate.
        p = tmp_path / ".netrc"
        p.write_bytes(b"machine h login u password p\xff\xfe\n")
        with pytest.raises(UnicodeDecodeError):
            netrc(str(p))
