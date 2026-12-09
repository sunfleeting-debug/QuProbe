"""Deterministic pytest suite for the installed ``netrc`` module.

All symbols are imported from the real installed ``netrc`` package; nothing is
imported from ``target_source_readonly``.
"""

import io
import locale
import os
import sys

import pytest

import netrc
from netrc import NetrcParseError
from netrc import netrc as netrc_cls
from netrc import _can_security_check, _getpwuid, _netrclex


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _parse_text(tmp_path, text, name=".netrc", encoding="utf-8"):
    """Write *text* to a temp file and parse it with the real netrc class."""
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return netrc_cls(str(path)), str(path)


requires_posix_security = pytest.mark.skipif(
    not _can_security_check(),
    reason="security check only runs on posix platforms with os.getuid",
)


def _default_netrc_obj():
    """A netrc instance that has not parsed anything (for direct method tests)."""
    return netrc_cls.__new__(netrc_cls)


def _is_utf8(enc):
    return enc.lower().replace("-", "").replace("_", "") == "utf8"


# --------------------------------------------------------------------------- #
# module surface
# --------------------------------------------------------------------------- #

def test_dunder_all():
    assert netrc.__all__ == ["netrc", "NetrcParseError"]


def test_imported_symbols_are_installed_module():
    # Guard against accidentally importing the read-only copy.
    assert netrc.__name__ == "netrc"
    assert netrc_cls.__module__ == "netrc"
    assert not netrc.__file__.endswith("target_source_readonly.py")


# --------------------------------------------------------------------------- #
# NetrcParseError
# --------------------------------------------------------------------------- #

def test_parse_error_defaults():
    exc = NetrcParseError("boom")
    assert exc.msg == "boom"
    assert exc.filename is None
    assert exc.lineno is None
    assert str(exc) == "boom (None, line None)"
    assert isinstance(exc, Exception)
    assert exc.args == ("boom",)


def test_parse_error_with_location():
    exc = NetrcParseError("bad", "/tmp/x", 7)
    assert exc.msg == "bad"
    assert exc.filename == "/tmp/x"
    assert exc.lineno == 7
    assert str(exc) == "bad (/tmp/x, line 7)"


def test_parse_error_can_be_raised_and_caught():
    with pytest.raises(NetrcParseError) as info:
        raise NetrcParseError("nope", "f", 3)
    assert info.value.filename == "f"
    assert info.value.lineno == 3


# --------------------------------------------------------------------------- #
# _netrclex
# --------------------------------------------------------------------------- #

def test_lexer_init_state():
    fp = io.StringIO("data")
    lex = _netrclex(fp)
    assert lex.lineno == 1
    assert lex.instream is fp
    assert lex.whitespace == "\n\t\r "
    assert lex.pushback == []


def test_lexer_simple_tokens():
    lex = _netrclex(io.StringIO("machine host login"))
    assert lex.get_token() == "machine"
    assert lex.get_token() == "host"
    assert lex.get_token() == "login"
    assert lex.get_token() is None


def test_lexer_skips_all_whitespace_kinds():
    lex = _netrclex(io.StringIO(" \t\r\n  a \t\n b "))
    assert lex.get_token() == "a"
    assert lex.get_token() == "b"
    assert lex.get_token() is None


def test_lexer_counts_lines():
    lex = _netrclex(io.StringIO("a\nb\n\nc"))
    assert lex.lineno == 1
    assert lex.get_token() == "a"
    assert lex.lineno == 2
    assert lex.get_token() == "b"
    assert lex.lineno == 3
    assert lex.get_token() == "c"
    assert lex.lineno == 4


def test_lexer_read_char_counts_newlines():
    lex = _netrclex(io.StringIO("\n\nx"))
    assert lex._read_char() == "\n"
    assert lex.lineno == 2
    assert lex._read_char() == "\n"
    assert lex.lineno == 3
    assert lex._read_char() == "x"
    assert lex.lineno == 3
    assert lex._read_char() == ""


def test_lexer_quoted_token_with_spaces():
    lex = _netrclex(io.StringIO('"hello world" next'))
    assert lex.get_token() == "hello world"
    assert lex.get_token() == "next"


def test_lexer_quoted_token_escape():
    # source characters: " a \ " b "
    lex = _netrclex(io.StringIO('"a\\"b"'))
    assert lex.get_token() == 'a"b'


def test_lexer_quoted_token_backslash_escape():
    lex = _netrclex(io.StringIO('"a\\\\b"'))
    assert lex.get_token() == "a\\b"


def test_lexer_quoted_token_unterminated_returns_rest():
    lex = _netrclex(io.StringIO('"abc'))
    assert lex.get_token() == "abc"


def test_lexer_unquoted_escape_blanks_whitespace():
    # characters: a \ <space> b
    lex = _netrclex(io.StringIO("a\\ b"))
    assert lex.get_token() == "a b"


def test_lexer_trailing_backslash_is_dropped():
    lex = _netrclex(io.StringIO("a\\"))
    assert lex.get_token() == "a"


def test_lexer_push_token_lifo_queue():
    lex = _netrclex(io.StringIO("a b"))
    assert lex.get_token() == "a"
    lex.push_token("X")
    lex.push_token("Y")
    assert lex.get_token() == "X"
    assert lex.get_token() == "Y"
    assert lex.get_token() == "b"


def test_lexer_push_token_empty():
    lex = _netrclex(io.StringIO("a"))
    lex.push_token("")
    assert lex.pushback == [""]
    assert lex.get_token() == ""


def test_lexer_push_token_none_is_returned():
    lex = _netrclex(io.StringIO("a"))
    lex.push_token(None)
    assert lex.get_token() is None
    assert lex.pushback == []
    assert lex.get_token() == "a"


def test_lexer_empty_quoted_token_is_empty_string():
    lex = _netrclex(io.StringIO('"" next'))
    assert lex.get_token() == ""
    assert lex.get_token() == "next"


def test_lexer_eof_returns_none():
    lex = _netrclex(io.StringIO("token"))
    assert lex.get_token() == "token"
    assert lex.get_token() is None
    assert lex.get_token() is None


def test_lexer_empty_stream():
    lex = _netrclex(io.StringIO(""))
    assert lex.get_token() is None
    assert lex.lineno == 1


def test_lexer_whitespace_only_stream():
    lex = _netrclex(io.StringIO(" \n\t\r "))
    assert lex.get_token() is None


# --------------------------------------------------------------------------- #
# _can_security_check / _getpwuid
# --------------------------------------------------------------------------- #

def test_can_security_check_matches_platform():
    expected = os.name == "posix" and hasattr(os, "getuid")
    assert _can_security_check() is expected


def test_getpwuid_known_user_is_string():
    name = _getpwuid(os.getuid())
    assert isinstance(name, str)
    assert name


def test_getpwuid_unknown_user_falls_back_to_uid_string():
    bogus = 2 ** 31 - 1
    assert _getpwuid(bogus) == "uid %d" % bogus


# --------------------------------------------------------------------------- #
# basic parsing
# --------------------------------------------------------------------------- #

def test_empty_file(tmp_path):
    n, _ = _parse_text(tmp_path, "")
    assert n.hosts == {}
    assert n.macros == {}
    assert n.authenticators("anything") is None


def test_whitespace_only_file(tmp_path):
    n, _ = _parse_text(tmp_path, "   \n\t\r\n")
    assert n.hosts == {}


def test_single_machine_full_entry(tmp_path):
    n, _ = _parse_text(
        tmp_path, "machine example.com login alice account acc password secret\n"
    )
    assert n.hosts == {"example.com": ("alice", "acc", "secret")}
    assert n.authenticators("example.com") == ("alice", "acc", "secret")


def test_user_is_alias_for_login(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h user bob password pw\n")
    assert n.authenticators("h") == ("bob", "", "pw")


def test_missing_login_account_password_default_to_empty(tmp_path):
    n, _ = _parse_text(tmp_path, "machine only\n")
    assert n.authenticators("only") == ("", "", "")


def test_login_keyword_without_value_yields_empty(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h login\n")
    assert n.authenticators("h") == ("", "", "")


def test_account_keyword_without_value_yields_empty(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h account\n")
    assert n.authenticators("h") == ("", "", "")


def test_password_keyword_without_value_yields_empty(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h password\n")
    assert n.authenticators("h") == ("", "", "")


def test_empty_quoted_value_is_empty_string(tmp_path):
    n, _ = _parse_text(tmp_path, 'machine h login "" password ""\n')
    assert n.authenticators("h") == ("", "", "")


def test_multiple_machines_preserve_order(tmp_path):
    text = (
        "machine a login ua password pa\n"
        "machine b login ub password pb\n"
        "machine c login uc password pc\n"
    )
    n, _ = _parse_text(tmp_path, text)
    assert list(n.hosts) == ["a", "b", "c"]
    assert n.authenticators("b") == ("ub", "", "pb")


def test_default_entry_used_as_fallback(tmp_path):
    text = "default login dave password dp\nmachine m login u password p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("m") == ("u", "", "p")
    assert n.authenticators("other") == ("dave", "", "dp")
    assert "default" in n.hosts


def test_default_entry_no_name_needed(tmp_path):
    n, _ = _parse_text(tmp_path, "default\n")
    assert n.authenticators("x") == ("", "", "")


def test_repeated_keys_last_wins(tmp_path):
    text = "machine h login a login b user c password p1 password p2\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("c", "", "p2")


def test_quoted_tokens_with_spaces(tmp_path):
    text = 'machine "my host" login "user name" password "p w d"\n'
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("my host") == ("user name", "", "p w d")


def test_utf8_content_round_trips(tmp_path):
    n, _ = _parse_text(tmp_path, "machine caf\u00e9 login alice password p\n")
    assert n.authenticators("caf\u00e9") == ("alice", "", "p")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        netrc_cls(str(tmp_path / "does-not-exist"))


# --------------------------------------------------------------------------- #
# comments
# --------------------------------------------------------------------------- #

def test_comment_only_file(tmp_path):
    n, _ = _parse_text(tmp_path, "# just a comment\n# another one\n")
    assert n.hosts == {}
    assert n.macros == {}


def test_glued_hash_token_at_toplevel_is_skipped(tmp_path):
    # A '#' glued to the rest of a line forms a token that still counts as a
    # comment token, so the following words become new toplevel tokens.
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "#comment glued\n")
    assert "bad toplevel token 'glued'" in info.value.msg


def test_glued_hash_inside_entry_swallows_rest_of_line(tmp_path):
    text = "machine h login u #strictly-not-comment\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "")


def test_trailing_comment_does_not_break_entry(tmp_path):
    text = "machine h login u password p # trailing comment\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "p")


def test_comment_inside_entry(tmp_path):
    text = (
        "machine h\n"
        "    login u\n"
        "    # a comment line\n"
        "    password p\n"
    )
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "p")


def test_multichar_hash_token_on_new_line_is_skipped(tmp_path):
    text = "machine h login u\n#not-a-single-hash\npassword p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "p")


# --------------------------------------------------------------------------- #
# macros
# --------------------------------------------------------------------------- #

def test_macdef_simple(tmp_path):
    text = "macdef m1\necho hi\necho bye\n\nmachine h login u password p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.macros == {"m1": ["echo hi\n", "echo bye\n"]}
    assert n.authenticators("h") == ("u", "", "p")


def test_macdef_empty_body(tmp_path):
    n, _ = _parse_text(tmp_path, "macdef empty\n\n")
    assert n.macros == {"empty": []}


def test_macdef_missing_null_line_terminator(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "macdef m\nline without terminator\n")
    assert "Macro definition missing null line terminator" in info.value.msg


def test_macdef_multiple_definitions(tmp_path):
    text = "macdef first\none\n\nmacdef second\ntwo\nthree\n\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.macros == {"first": ["one\n"], "second": ["two\n", "three\n"]}


def test_macdef_does_not_create_host(tmp_path):
    n, _ = _parse_text(tmp_path, "macdef m\ncmd\n\n")
    assert n.hosts == {}


# --------------------------------------------------------------------------- #
# parse errors
# --------------------------------------------------------------------------- #

def test_bad_toplevel_token(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "bogus token\n")
    assert "bad toplevel token" in info.value.msg
    assert info.value.lineno == 1


def test_missing_machine_name(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "machine\n")
    assert "missing 'machine' name" in info.value.msg


def test_missing_machine_name_at_eof_without_newline(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "machine")
    assert "missing 'machine' name" in info.value.msg


def test_bad_follower_token(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "machine h bogus value\n")
    assert "bad follower token" in info.value.msg


def test_error_location_reported(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "machine h nope\n")
    err = info.value
    assert err.filename is not None
    # The terminating newline is consumed while tokenizing 'nope', so the
    # lexer has already advanced to line 2 when the error is raised.
    assert err.lineno == 2
    assert err.filename in str(err)
    assert "line 2" in str(err)


def test_error_line_number_after_blank_lines(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "\n\nbogus\n")
    # two leading newlines plus the one terminating 'bogus'
    assert info.value.lineno == 4


# --------------------------------------------------------------------------- #
# authenticators
# --------------------------------------------------------------------------- #

def test_authenticators_unknown_without_default(tmp_path):
    n, _ = _parse_text(tmp_path, "machine known login u password p\n")
    assert n.authenticators("unknown") is None


def test_authenticators_prefers_exact_match_over_default(tmp_path):
    text = "default login d password dp\nmachine m login u password p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("m") == ("u", "", "p")


# --------------------------------------------------------------------------- #
# repr / round-trip
# --------------------------------------------------------------------------- #

def test_repr_exact_format(tmp_path):
    n, _ = _parse_text(
        tmp_path,
        "machine h1 login u1 password p1\n"
        "machine h2 login u2 account a2 password p2\n",
    )
    expected = (
        "machine h1\n"
        "\tlogin u1\n"
        "\tpassword p1\n"
        "machine h2\n"
        "\tlogin u2\n"
        "\taccount a2\n"
        "\tpassword p2\n"
    )
    assert repr(n) == expected


def test_repr_omits_empty_account(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h login u password p\n")
    assert "account" not in repr(n)


def test_repr_includes_macros(tmp_path):
    n, _ = _parse_text(tmp_path, "macdef m\ncmd1\ncmd2\n\n")
    assert repr(n) == "macdef m\ncmd1\ncmd2\n\n"


def test_repr_round_trip(tmp_path):
    text = (
        "machine a login ua account aa password pa\n"
        "default login d account da password dp\n"
        "macdef mm\nline one\nline two\n\n"
    )
    n, _ = _parse_text(tmp_path, text)
    n2, _ = _parse_text(tmp_path, repr(n), name="roundtrip.netrc")
    assert n2.hosts == n.hosts
    assert n2.macros == n.macros


def test_repr_empty_instance():
    n = _default_netrc_obj()
    n.hosts = {}
    n.macros = {}
    assert repr(n) == ""


# --------------------------------------------------------------------------- #
# unicode decode fallback
# --------------------------------------------------------------------------- #

def test_locale_fallback_for_non_utf8_bytes(tmp_path):
    enc = locale.getencoding()
    if _is_utf8(enc):
        pytest.skip("locale encoding is UTF-8; fallback branch not reachable")
    text = "machine caf\u00e9 login u password p\n"
    try:
        raw = text.encode(enc)
    except UnicodeEncodeError:
        pytest.skip("locale encoding cannot represent test text")
    path = tmp_path / ".netrc"
    path.write_bytes(raw)
    n = netrc_cls(str(path))
    assert n.authenticators("caf\u00e9") == ("u", "", "p")


def test_invalid_bytes_raise_unicode_error_under_utf8_locale(tmp_path):
    enc = locale.getencoding()
    if not _is_utf8(enc):
        pytest.skip("locale encoding is not UTF-8")
    path = tmp_path / ".netrc"
    path.write_bytes(b"machine \xff\xfe login u password p\n")
    with pytest.raises(UnicodeDecodeError):
        netrc_cls(str(path))


# --------------------------------------------------------------------------- #
# security check (posix only)
# --------------------------------------------------------------------------- #

@requires_posix_security
def test_security_check_accepts_private_owned_file(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("machine m login u password p\n")
    os.chmod(path, 0o600)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        # owner matches and no group/other bits -> no exception
        n._security_check(fp, True, "u")


@requires_posix_security
def test_security_check_rejects_permissive_mode(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("machine m login u password p\n")
    os.chmod(path, 0o644)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        with pytest.raises(NetrcParseError) as info:
            n._security_check(fp, True, "u")
    assert "access too permissive" in info.value.msg


@requires_posix_security
def test_security_check_rejects_group_write_only(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, 0o620)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        with pytest.raises(NetrcParseError):
            n._security_check(fp, True, "u")


@requires_posix_security
def test_security_check_rejects_owner_mismatch(tmp_path, monkeypatch):
    path = tmp_path / ".netrc"
    path.write_text("machine m login u password p\n")
    os.chmod(path, 0o600)
    actual_uid = os.stat(path).st_uid
    fake_uid = actual_uid + 1 if actual_uid != 2 ** 31 - 1 else 0
    monkeypatch.setattr(os, "getuid", lambda: fake_uid)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        with pytest.raises(NetrcParseError) as info:
            n._security_check(fp, True, "u")
    assert "does not match" in info.value.msg


@requires_posix_security
def test_security_check_skipped_for_non_default_file(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, 0o644)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        n._security_check(fp, False, "u")


@requires_posix_security
def test_security_check_skipped_for_anonymous(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, 0o644)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        n._security_check(fp, True, "anonymous")


@requires_posix_security
def test_default_file_is_read_from_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    path = home / ".netrc"
    path.write_text("machine m login u password p\n")
    os.chmod(path, 0o600)
    monkeypatch.setattr(os.path, "expanduser", lambda arg: str(home))
    n = netrc_cls()
    assert n.authenticators("m") == ("u", "", "p")


@requires_posix_security
def test_default_file_permissive_raises_during_parse(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    path = home / ".netrc"
    path.write_text("machine m login u password p\n")
    os.chmod(path, 0o644)
    monkeypatch.setattr(os.path, "expanduser", lambda arg: str(home))
    with pytest.raises(NetrcParseError):
        netrc_cls()


@requires_posix_security
def test_default_file_anonymous_login_skips_mode_check(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    path = home / ".netrc"
    path.write_text("machine m login anonymous password p\n")
    os.chmod(path, 0o644)
    monkeypatch.setattr(os.path, "expanduser", lambda arg: str(home))
    n = netrc_cls()
    assert n.authenticators("m") == ("anonymous", "", "p")


# --------------------------------------------------------------------------- #
# misc
# --------------------------------------------------------------------------- #

def test_hosts_and_macros_are_plain_dicts(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h login u password p\n")
    assert type(n.hosts) is dict
    assert type(n.macros) is dict


def test_default_file_encoding_is_utf8_preferred(tmp_path):
    # A valid UTF-8 file must parse without touching the locale fallback.
    n, _ = _parse_text(tmp_path, "machine \u00fc login u password p\n")
    assert n.authenticators("\u00fc") == ("u", "", "p")


# --------------------------------------------------------------------------- #
# refinement pass: platform helpers and security-check branches
# --------------------------------------------------------------------------- #

def test_can_security_check_false_when_os_is_not_posix(monkeypatch):
    monkeypatch.setattr(netrc.os, "name", "nt")
    assert _can_security_check() is False


def test_can_security_check_false_without_getuid(monkeypatch):
    monkeypatch.delattr(netrc.os, "getuid", raising=False)
    assert _can_security_check() is False


def test_getpwuid_import_error_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "pwd", None)
    assert _getpwuid(4242) == "uid 4242"


@requires_posix_security
def test_security_check_accepts_owner_only_read(tmp_path):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, 0o400)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        n._security_check(fp, True, "u")


@requires_posix_security
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o606, 0o700 | 0o001])
def test_security_check_rejects_any_group_or_other_bits(tmp_path, mode):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, mode)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        with pytest.raises(NetrcParseError):
            n._security_check(fp, True, "u")


@requires_posix_security
def test_security_check_owner_error_names_both_users(tmp_path, monkeypatch):
    path = tmp_path / ".netrc"
    path.write_text("x")
    os.chmod(path, 0o600)
    actual_uid = os.stat(path).st_uid
    fake_uid = 2 ** 31 - 1 if actual_uid != 2 ** 31 - 1 else 0
    monkeypatch.setattr(os, "getuid", lambda: fake_uid)
    n = _default_netrc_obj()
    with open(path, "rb") as fp:
        with pytest.raises(NetrcParseError) as info:
            n._security_check(fp, True, "u")
    # both owners are rendered through _getpwuid (name or "uid N" fallback)
    assert _getpwuid(actual_uid) in str(info.value)
    assert _getpwuid(fake_uid) in str(info.value)
    assert "does not match" in str(info.value)


# --------------------------------------------------------------------------- #
# refinement pass: parsing quirks
# --------------------------------------------------------------------------- #

def test_crlf_and_tab_indentation(tmp_path):
    text = "machine h\r\n\tlogin u\r\n\tpassword p\r\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "p")


def test_login_and_password_values_may_start_with_hash(tmp_path):
    text = "machine h login #user password #pass\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("#user", "", "#pass")


def test_machine_redefinition_last_wins(tmp_path):
    text = "machine h login a password p\nmachine h login b password q\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("b", "", "q")
    assert list(n.hosts) == ["h"]


def test_default_redefinition_last_wins(tmp_path):
    text = "default login a password p\ndefault login b password q\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("anything") == ("b", "", "q")


def test_machine_named_default_is_explicit_entry(tmp_path):
    text = "machine default login u password p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("default") == ("u", "", "p")
    assert n.authenticators("other") == ("u", "", "p")


def test_repr_of_machine_named_default(tmp_path):
    n, _ = _parse_text(tmp_path, "machine default login u password p\n")
    assert repr(n) == "machine default\n\tlogin u\n\tpassword p\n"


def test_macdef_missing_name_raises(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "macdef\n")
    assert "Macro definition missing null line terminator" in info.value.msg


def test_quoted_macdef_name_stops_at_newline(tmp_path):
    # The closing quote is followed directly by the newline that terminates
    # the macro, so the macro body ends up empty.
    n, _ = _parse_text(tmp_path, 'macdef "my macro"\n\n')
    assert n.macros == {"my macro": []}


def test_quoted_macdef_name_then_body_is_a_toplevel_error(tmp_path):
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, 'macdef "my macro"\ncmd\n\n')
    assert "bad toplevel token 'cmd'" in info.value.msg


def test_macdef_content_preserved_verbatim(tmp_path):
    text = "macdef m\nline with spaces  \n\tindented\n\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.macros == {"m": ["line with spaces  \n", "\tindented\n"]}


def test_macros_only_file_has_no_authenticators(tmp_path):
    n, _ = _parse_text(tmp_path, "macdef m\ncmd\n\n")
    assert n.hosts == {}
    assert n.macros == {"m": ["cmd\n"]}
    assert n.authenticators("any") is None


def test_host_values_are_tuples(tmp_path):
    n, _ = _parse_text(tmp_path, "machine h login u account a password p\n")
    assert isinstance(n.hosts["h"], tuple)
    assert n.hosts["h"] == ("u", "a", "p")


def test_lexer_quoted_escape_at_eof_drops_escape(tmp_path):
    lex = _netrclex(io.StringIO('"abc\\'))
    assert lex.get_token() == "abc"


def test_parse_with_leading_blank_lines_and_glued_comment(tmp_path):
    text = "\n\n#header\n\nmachine h login u password p\n"
    n, _ = _parse_text(tmp_path, text)
    assert n.authenticators("h") == ("u", "", "p")
    assert list(n.hosts) == ["h"]


def test_hash_space_comment_after_blank_lines_is_a_toplevel_error(tmp_path):
    # The single-'#' line comment only triggers when the lexer's line counter
    # is unchanged, so leading blank lines defeat it and the text after '#'
    # is read as a new toplevel token.
    with pytest.raises(NetrcParseError) as info:
        _parse_text(tmp_path, "\n\n# header\n\nmachine h login u password p\n")
    assert "bad toplevel token 'header'" in info.value.msg
