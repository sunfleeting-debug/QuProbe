"""Deterministic pytest unit tests for the stdlib ``netrc`` module."""

import io
import os

import pytest

import netrc
from netrc import netrc as NetrcClass, NetrcParseError, _netrclex


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def tokenize(text):
    lx = _netrclex(io.StringIO(text))
    out = []
    while True:
        t = lx.get_token()
        if t == "":
            break
        out.append(t)
    return out


def make_netrc(tmp_path, text, name=".netrc", encoding="utf-8", **kwargs):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return NetrcClass(str(path), **kwargs)


# ---------------------------------------------------------------------------
# NetrcParseError
# ---------------------------------------------------------------------------

class TestNetrcParseError:
    def test_is_exception(self):
        assert issubclass(NetrcParseError, Exception)

    def test_default_attributes(self):
        err = NetrcParseError("boom")
        assert err.msg == "boom"
        assert err.filename is None
        assert err.lineno is None
        assert err.args == ("boom",)
        assert str(err) == "boom (None, line None)"

    def test_full_attributes_and_str(self):
        err = NetrcParseError("bad", "/tmp/x", 7)
        assert (err.msg, err.filename, err.lineno) == ("bad", "/tmp/x", 7)
        assert str(err) == "bad (/tmp/x, line 7)"

    def test_raisable_and_catchable(self):
        with pytest.raises(NetrcParseError) as excinfo:
            raise NetrcParseError("oops", "f", 3)
        assert excinfo.value.lineno == 3


# ---------------------------------------------------------------------------
# _netrclex
# ---------------------------------------------------------------------------

class TestLexer:
    def test_simple_tokens(self):
        assert tokenize("machine foo") == ["machine", "foo"]

    def test_all_whitespace_kinds(self):
        assert tokenize("\n\t\r machine   foo\n") == ["machine", "foo"]

    def test_newlines_increment_lineno(self):
        lx = _netrclex(io.StringIO("a\nb\nc"))
        assert lx.lineno == 1
        lx.get_token()
        assert lx.lineno == 2
        lx.get_token()
        assert lx.lineno == 3

    def test_quoted_token_preserves_spaces(self):
        assert tokenize('"hello world"') == ["hello world"]

    def test_quoted_token_with_escaped_quote(self):
        assert tokenize('"a\\"b"') == ['a"b']

    def test_quoted_token_with_escaped_backslash(self):
        assert tokenize('"a\\\\b"') == ["a\\b"]

    def test_unquoted_backslash_escapes_space(self):
        assert tokenize("a\\ b") == ["a b"]

    def test_unquoted_backslash_escapes_quote(self):
        assert tokenize("a\\\"b") == ['a"b']

    def test_push_token_takes_priority(self):
        lx = _netrclex(io.StringIO("one two"))
        assert lx.get_token() == "one"
        lx.push_token("pushed")
        assert lx.get_token() == "pushed"
        assert lx.get_token() == "two"

    def test_pushback_is_fifo(self):
        lx = _netrclex(io.StringIO(""))
        lx.push_token("a")
        lx.push_token("b")
        assert lx.get_token() == "a"
        assert lx.get_token() == "b"

    def test_empty_stream_returns_empty_string(self):
        assert _netrclex(io.StringIO("")).get_token() == ""

    def test_whitespace_only_stream_returns_empty_string(self):
        assert _netrclex(io.StringIO("   \n\t ")).get_token() == ""

    def test_attributes(self):
        lx = _netrclex(io.StringIO("x"))
        assert lx.lineno == 1
        assert lx.whitespace == "\n\t\r "
        assert lx.pushback == []


# ---------------------------------------------------------------------------
# parsing machine / default entries
# ---------------------------------------------------------------------------

class TestParsingEntries:
    def test_single_machine_full(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo login u account a password p\n")
        assert n.hosts == {"foo": ("u", "a", "p")}
        assert n.macros == {}

    def test_user_alias_for_login(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo user bob password p\n")
        assert n.hosts["foo"] == ("bob", "", "p")

    def test_missing_fields_default_empty(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo login u\n")
        assert n.hosts["foo"] == ("u", "", "")

    def test_machine_with_no_followers(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo\nmachine bar login y\n")
        assert n.hosts["foo"] == ("", "", "")
        assert n.hosts["bar"] == ("y", "", "")

    def test_multiple_machines(self, tmp_path):
        n = make_netrc(
            tmp_path,
            "machine a login ua password pa\nmachine b login ub password pb\n")
        assert n.hosts == {"a": ("ua", "", "pa"), "b": ("ub", "", "pb")}

    def test_machine_keyword_terminates_previous_entry(self, tmp_path):
        n = make_netrc(tmp_path, "machine a login ua\nmachine b login ub\n")
        assert n.hosts == {"a": ("ua", "", ""), "b": ("ub", "", "")}

    def test_default_entry(self, tmp_path):
        n = make_netrc(tmp_path, "default login anon password pw\n")
        assert n.hosts == {"default": ("anon", "", "pw")}

    def test_duplicate_machine_last_wins(self, tmp_path):
        n = make_netrc(
            tmp_path, "machine a login x\nmachine a login y password z\n")
        assert n.hosts["a"] == ("y", "", "z")

    def test_quoted_values(self, tmp_path):
        n = make_netrc(tmp_path, 'machine foo login "my user" password "p w"\n')
        assert n.hosts["foo"] == ("my user", "", "p w")

    def test_empty_file(self, tmp_path):
        n = make_netrc(tmp_path, "")
        assert n.hosts == {}
        assert n.macros == {}

    def test_whitespace_only_file(self, tmp_path):
        n = make_netrc(tmp_path, "  \n\t\n   \n")
        assert n.hosts == {}

    def test_crlf_line_endings(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo login u\r\npassword p\r\n")
        assert n.hosts["foo"] == ("u", "", "p")

    def test_default_after_machine(self, tmp_path):
        n = make_netrc(tmp_path, "machine a login x\ndefault login d\n")
        assert n.hosts == {"a": ("x", "", ""), "default": ("d", "", "")}

    def test_embedded_hash_in_token(self, tmp_path):
        n = make_netrc(tmp_path, "machine h login a#b\n")
        assert n.hosts["h"] == ("a#b", "", "")

    def test_locale_fallback_for_non_utf8_file(self, tmp_path):
        path = tmp_path / ".netrc"
        with open(str(path), "w", encoding="locale") as fh:
            fh.write("machine h login éè password p\n")
        with open(str(path), "rb") as fh:
            raw = fh.read()
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            pytest.skip("locale encoding is utf-8; fallback not exercised")
        n = NetrcClass(str(path))
        assert n.hosts["h"][0] == "éè"
        assert n.hosts["h"][2] == "p"


# ---------------------------------------------------------------------------
# comments
# ---------------------------------------------------------------------------

class TestComments:
    def test_full_line_comment_toplevel(self, tmp_path):
        n = make_netrc(tmp_path, "# a comment\nmachine foo login u password p\n")
        assert n.hosts == {"foo": ("u", "", "p")}

    def test_comment_inside_entry(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo\n# comment\nlogin u\npassword p\n")
        assert n.hosts["foo"] == ("u", "", "p")

    def test_hash_only_token_at_toplevel(self, tmp_path):
        n = make_netrc(tmp_path, "#\nmachine foo login u\n")
        assert n.hosts == {"foo": ("u", "", "")}

    def test_inline_comment_strips_rest_of_line(self, tmp_path):
        n = make_netrc(
            tmp_path,
            "machine foo login u #comment password ignored\npassword p\n")
        assert n.hosts["foo"] == ("u", "", "p")

    def test_inline_comment_inside_entry(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo\nlogin u # trailing\npassword p\n")
        assert n.hosts["foo"] == ("u", "", "p")


# ---------------------------------------------------------------------------
# macdef / macros
# ---------------------------------------------------------------------------

class TestMacros:
    def test_macdef_body_captured(self, tmp_path):
        n = make_netrc(tmp_path, "macdef m\nline1\nline2\n\n")
        assert n.macros == {"m": ["line1\n", "line2\n"]}

    def test_macdef_body_preserves_leading_whitespace(self, tmp_path):
        n = make_netrc(tmp_path, "macdef m\n  echo hi\n\n")
        assert n.macros == {"m": ["  echo hi\n"]}

    def test_macdef_then_machine(self, tmp_path):
        n = make_netrc(tmp_path, "macdef m\necho hi\n\nmachine h login x\n")
        assert n.macros == {"m": ["echo hi\n"]}
        assert n.hosts == {"h": ("x", "", "")}

    def test_empty_macro(self, tmp_path):
        n = make_netrc(tmp_path, "macdef m\n\nmachine h login x\n")
        assert n.macros == {"m": []}
        assert n.hosts == {"h": ("x", "", "")}

    def test_macdef_missing_terminator_raises(self, tmp_path):
        with pytest.raises(NetrcParseError) as excinfo:
            make_netrc(tmp_path, "macdef m\nno terminator")
        assert "null line terminator" in str(excinfo.value)

    def test_multiple_macros(self, tmp_path):
        n = make_netrc(tmp_path, "macdef a\nx\n\nmacdef b\ny\n\n")
        assert n.macros == {"a": ["x\n"], "b": ["y\n"]}


# ---------------------------------------------------------------------------
# parse errors
# ---------------------------------------------------------------------------

class TestParseErrors:
    def test_bad_toplevel_token(self, tmp_path):
        with pytest.raises(NetrcParseError) as excinfo:
            make_netrc(tmp_path, "bogus x\n")
        assert "bad toplevel token" in excinfo.value.msg

    def test_missing_machine_name(self, tmp_path):
        with pytest.raises(NetrcParseError) as excinfo:
            make_netrc(tmp_path, "machine\n")
        assert "missing" in excinfo.value.msg

    def test_missing_macdef_name(self, tmp_path):
        with pytest.raises(NetrcParseError) as excinfo:
            make_netrc(tmp_path, "macdef\n\n")
        assert "missing" in excinfo.value.msg

    def test_bad_follower_token(self, tmp_path):
        with pytest.raises(NetrcParseError) as excinfo:
            make_netrc(tmp_path, "machine foo badtoken bar\n")
        assert "bad follower token" in excinfo.value.msg

    def test_error_records_filename_and_lineno(self, tmp_path):
        path = tmp_path / ".netrc"
        path.write_text("machine foo login u\nbogus\n", encoding="utf-8")
        with pytest.raises(NetrcParseError) as excinfo:
            NetrcClass(str(path))
        assert excinfo.value.filename == str(path)
        # The lexer consumes the trailing newline while reading the offending
        # token, so the reported line is 3 (one past the token's own line).
        assert excinfo.value.lineno == 3

    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            NetrcClass(str(tmp_path / "does_not_exist"))


# ---------------------------------------------------------------------------
# authenticators
# ---------------------------------------------------------------------------

class TestAuthenticators:
    def test_exact_host(self, tmp_path):
        n = make_netrc(
            tmp_path,
            "machine foo login u password p\ndefault login d password dp\n")
        assert n.authenticators("foo") == ("u", "", "p")

    def test_falls_back_to_default(self, tmp_path):
        n = make_netrc(tmp_path, "default login d password dp\n")
        assert n.authenticators("anything") == ("d", "", "dp")

    def test_returns_none_when_absent(self, tmp_path):
        n = make_netrc(tmp_path, "machine foo login u\n")
        assert n.authenticators("missing") is None

    def test_empty_netrc_returns_none(self, tmp_path):
        n = make_netrc(tmp_path, "")
        assert n.authenticators("host") is None


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------

class TestRepr:
    def test_repr_single_machine(self, tmp_path):
        n = make_netrc(tmp_path, "machine h login u password p\n")
        assert repr(n) == "machine h\n\tlogin u\n\tpassword p\n"

    def test_repr_includes_account_when_present(self, tmp_path):
        n = make_netrc(tmp_path, "machine h login u account a password p\n")
        assert repr(n) == "machine h\n\tlogin u\n\taccount a\n\tpassword p\n"

    def test_repr_omits_account_when_empty(self, tmp_path):
        n = make_netrc(tmp_path, "machine h login u password p\n")
        assert "\taccount" not in repr(n)

    def test_repr_includes_macros(self, tmp_path):
        n = make_netrc(tmp_path, "macdef m\necho hi\n\n")
        assert repr(n) == "macdef m\necho hi\n\n"

    def test_repr_roundtrip(self, tmp_path):
        text = "machine h login u account a password p\n"
        n = make_netrc(tmp_path, text)
        reparsed = make_netrc(tmp_path, repr(n), name="roundtrip")
        assert reparsed.hosts == n.hosts
        assert repr(reparsed) == repr(n)


# ---------------------------------------------------------------------------
# security check helpers
# ---------------------------------------------------------------------------

class TestSecurityCheck:
    def test_can_security_check_matches_platform(self):
        expected = os.name == "posix" and hasattr(os, "getuid")
        assert netrc._can_security_check() == expected

    def test_getpwuid_fallback_on_bad_uid(self):
        result = netrc._getpwuid(2 ** 31 - 1)
        assert isinstance(result, str)
        assert result

    def test_security_check_skipped_for_explicit_file(self, tmp_path):
        n = make_netrc(tmp_path, "machine h login u password p\n")
        assert n.hosts["h"] == ("u", "", "p")

    def test_security_check_invoked_with_login(self, tmp_path, monkeypatch):
        seen = {}
        real = NetrcClass._security_check

        def spy(self, fp, default_netrc, login):
            seen["default_netrc"] = default_netrc
            seen["login"] = login
            return real(self, fp, default_netrc, login)

        monkeypatch.setattr(NetrcClass, "_security_check", spy)
        make_netrc(tmp_path, "machine h login bob password p\n")
        assert seen == {"default_netrc": False, "login": "bob"}

    @pytest.mark.skipif(not (os.name == "posix" and hasattr(os, "getuid")),
                        reason="permission checks only on posix")
    def test_too_permissive_default_file_raises(self, tmp_path, monkeypatch):
        path = tmp_path / ".netrc"
        path.write_text("machine h login bob password p\n", encoding="utf-8")
        os.chmod(str(path), 0o666)
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path))
        with pytest.raises(NetrcParseError) as excinfo:
            NetrcClass()
        assert "too permissive" in str(excinfo.value)

